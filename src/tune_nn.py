"""
Подбор гиперпараметров DrugMoE на итоговых данных — по тому же протоколу, что XGBoost (tune_xgb.py):
CV 3 фолда по пациентам на 60 000 обучающих пациентах, тест не используется. Покоординатно: на каждом этапе
перебирается один блок параметров, лучшее значение переходит в следующий этап; итог — лучшая из ВСЕХ
посчитанных конфигураций (как в tune_xgb.py). Отправная точка — текущая итоговая конфигурация.

Критерий — среднее по фолдам val_auc + val_r2_drug_macro (сеть одна на назначение и дозу).
Каждая конфигурация — отдельный запуск train_nn.py --no-test в <out>/<имя>/, готовые не пересчитываются.

    nohup caffeinate -is ~/miniconda3/envs/jupyter_env/bin/python -u src/tune_nn.py > results/nn_tune.log 2>&1 &

Итог: <out>/summary.csv, <out>/best.json и <out>/best_args.txt (аргументы train_nn.py для финальных запусков).
"""
import argparse
import itertools
import json
import os
import subprocess
import sys

import pandas as pd

BASE = dict(experts=16, hidden="1024 512 256", lr=3e-4, dropout=0.2, batch=512, wd=1e-3, lambda_reg=0.1,
            epoch_scale=0.5)

STAGES = [
    ("структура", {"experts": [8, 16, 32], "hidden": ["512 256 128", "1024 512 256", "2048 1024 512"]}),
    ("lr", {"lr": [1e-4, 3e-4, 1e-3]}),
    ("dropout", {"dropout": [0.1, 0.2, 0.3]}),
    ("weight_decay", {"wd": [1e-4, 1e-3, 1e-2]}),
    ("вес дозы", {"lambda_reg": [0.03, 0.1, 0.3]}),
    ("batch", {"batch": [256, 512, 1024]}),
    ("эпохи", {"epoch_scale": [0.5, 1.0]}),
]

# не подбираются: устройство модели и входы итоговой конфигурации
FIXED = ["--strategies", "joint_curriculum", "--normalize-doses", "--arch", "wide", "--dose-prior-init",
         "--patience", "100", "--class-skip", "--bin-numeric", "8", "--per-drug-es", "--dose-prior-onehot", "10",
         "--history", "--history-len", "5", "--note-prior"]


def name_of(c):
    return (f"e{c['experts']}_h{c['hidden'].replace(' ', '-')}_lr{c['lr']:g}_do{c['dropout']:g}_bs{c['batch']}"
            f"_wd{c['wd']:g}_lam{c['lambda_reg']:g}_es{c['epoch_scale']:g}")


def cfg_args(c):
    return ["--num-experts", str(c["experts"]), "--hidden", *c["hidden"].split(), "--lr", str(c["lr"]),
            "--dropout", str(c["dropout"]), "--batch-size", str(c["batch"]), "--weight-decay", str(c["wd"]),
            "--lambda-reg", str(c["lambda_reg"]), "--epoch-scale", str(c["epoch_scale"])]


def run_config(c, a):
    out = os.path.join(a.out, name_of(c))
    raw = os.path.join(out, "cv_raw.csv")
    if os.path.exists(raw) and len(pd.read_csv(raw)) >= a.k_folds:
        return out
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, "src/train_nn.py", "--data", a.data, "--seeds", "42", "--patients", str(a.patients),
           "--k-folds", str(a.k_folds), "--no-test", "--resume", "--out", out] + FIXED + cfg_args(c)
    print(f"  запуск {name_of(c)}", flush=True)
    with open(os.path.join(out, "nn.log"), "a") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    return out


def score_of(out):
    df = pd.read_csv(os.path.join(out, "cv_raw.csv"))
    m = df[["val_auc", "val_f1_t", "val_r2_drug_macro", "seconds"]].mean()
    sd = df[["val_auc", "val_r2_drug_macro"]].std()
    return dict(auc=m["val_auc"], f1_t=m["val_f1_t"], r2_macro=m["val_r2_drug_macro"],
                score=m["val_auc"] + m["val_r2_drug_macro"], auc_fold_sd=sd["val_auc"],
                r2_fold_sd=sd["val_r2_drug_macro"], sec_per_fold=m["seconds"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ds11n2_adm24_300.npz")
    ap.add_argument("--patients", type=int, default=60000)
    ap.add_argument("--k-folds", type=int, default=3)
    ap.add_argument("--out", default="results/nn_tune")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    cur, rows, seen = dict(BASE), [], set()
    for stage, grid in STAGES:
        print(f"\n=== этап «{stage}» | база: {name_of(cur)}", flush=True)
        keys = list(grid)
        stage_rows = []
        for values in itertools.product(*(grid[k] for k in keys)):
            c = dict(cur, **dict(zip(keys, values)))
            r = dict(stage=stage, name=name_of(c), **c, **score_of(run_config(c, a)))
            stage_rows.append(r)
            if r["name"] not in seen:
                rows.append(r)
                seen.add(r["name"])
            print(f"  {r['name']}: auc={r['auc']:.4f} r2={r['r2_macro']:.4f} score={r['score']:.4f} "
                  f"({r['sec_per_fold']:.0f} с/фолд)", flush=True)
        top = max(stage_rows, key=lambda r: r["score"])
        cur = {k: top[k] for k in BASE}
        pd.DataFrame(rows).to_csv(os.path.join(a.out, "summary.csv"), index=False)
        print(f"  лучшее на этапе: {top['name']}", flush=True)

    best_row = max(rows, key=lambda r: r["score"])          # лучшая из всех посчитанных конфигураций
    best = {k: best_row[k] for k in BASE}
    base_row = next(r for r in rows if r["name"] == name_of(BASE))
    print(f"\nИТОГ: {name_of(best)} score={best_row['score']:.4f} (исходная {base_row['score']:.4f}, "
          f"конфигураций {len(rows)})", flush=True)
    json.dump(dict(best=best, base=BASE, changed=best != BASE), open(os.path.join(a.out, "best.json"), "w"),
              indent=1, ensure_ascii=False)
    with open(os.path.join(a.out, "best_args.txt"), "w") as f:
        f.write(" ".join(cfg_args(best)) + "\n")


if __name__ == "__main__":
    main()
