"""
Подбор гиперпараметров нейросети покоординатно: на каждом этапе перебирается один блок параметров,
лучшее значение фиксируется и переходит в следующий этап.

Каждая конфигурация — отдельный запуск train_nn.py (CV без финального теста) в <out>/<имя>/.
Скрипт можно перезапускать: готовые конфигурации не пересчитываются, недосчитанные продолжаются (--resume).
Критерий — среднее по фолдам val_auc + val_r2_drug_macro (как при выборе эпохи в phase_score).

Запуск (из корня проекта, отдельно от сессии терминала):
    nohup caffeinate -i ~/miniconda3/envs/jupyter_env/bin/python src/sweep.py > results/sweep_ds5_full/sweep.log 2>&1 &
"""
import argparse
import itertools
import os
import subprocess
import sys

import pandas as pd

BASE = dict(experts=4, hidden="512 256 128", lr=1e-3, dropout=0.1, batch=1024, wd=1e-5, patience=8)

STAGES = [
    ("структура", {"experts": [4, 8, 16], "hidden": ["512 256 128", "1024 512 256"]}),
    ("lr", {"lr": [3e-4, 1e-3, 3e-3]}),
    ("dropout", {"dropout": [0.1, 0.2, 0.3]}),
    ("batch", {"batch": [512, 1024, 2048]}),
    ("weight_decay", {"wd": [1e-5, 1e-4, 1e-3]}),
    ("patience", {"patience": [8, 15]}),
]


def name_of(cfg):
    return (f"e{cfg['experts']}_h{cfg['hidden'].replace(' ', '-')}_lr{cfg['lr']:g}_do{cfg['dropout']:g}"
            f"_bs{cfg['batch']}_wd{cfg['wd']:g}_p{cfg['patience']}")


def run_config(cfg, args):
    out = os.path.join(args.out, name_of(cfg))
    raw = os.path.join(out, "cv_raw.csv")
    if os.path.exists(raw) and len(pd.read_csv(raw)) >= args.k_folds:
        return out
    os.makedirs(out, exist_ok=True)
    cmd = [sys.executable, "src/train_nn.py", "--data", args.data, "--strategies", "joint_curriculum",
           "--seeds", "42", "--patients", str(args.patients), "--k-folds", str(args.k_folds),
           "--normalize-doses", "--arch", "wide", "--dose-prior-init", "--no-test", "--resume",
           "--num-experts", str(cfg["experts"]), "--hidden", *cfg["hidden"].split(),
           "--lr", str(cfg["lr"]), "--dropout", str(cfg["dropout"]), "--batch-size", str(cfg["batch"]),
           "--weight-decay", str(cfg["wd"]), "--patience", str(cfg["patience"]), "--out", out]
    print(f"  запуск {name_of(cfg)}", flush=True)
    with open(os.path.join(out, "nn.log"), "a") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    return out


def score_of(out):
    df = pd.read_csv(os.path.join(out, "cv_raw.csv"))
    m = df[["val_auc", "val_f1_t", "val_r2_drug_macro", "val_r2_soft", "seconds"]].mean()
    return dict(auc=m["val_auc"], f1_t=m["val_f1_t"], r2_macro=m["val_r2_drug_macro"], r2_soft=m["val_r2_soft"],
                score=m["val_auc"] + m["val_r2_drug_macro"], sec_per_fold=m["seconds"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ds5_adm24_50.npz")
    ap.add_argument("--patients", type=int, default=0)
    ap.add_argument("--k-folds", type=int, default=3)
    ap.add_argument("--out", default="results/sweep_ds5_full")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    best, rows = dict(BASE), []
    for stage, grid in STAGES:
        print(f"\n=== этап «{stage}» | база: {name_of(best)}", flush=True)
        keys = list(grid)
        stage_rows = []
        for values in itertools.product(*(grid[k] for k in keys)):
            cfg = dict(best, **dict(zip(keys, values)))
            r = dict(stage=stage, name=name_of(cfg), **cfg, **score_of(run_config(cfg, args)))
            stage_rows.append(r)
            print(f"  {r['name']}: auc={r['auc']:.4f} r2={r['r2_macro']:.4f} score={r['score']:.4f} "
                  f"({r['sec_per_fold']:.0f} с/фолд)", flush=True)
        top = max(stage_rows, key=lambda r: r["score"])
        best = {k: top[k] for k in BASE}
        rows += stage_rows
        pd.DataFrame(rows).to_csv(os.path.join(args.out, "sweep_summary.csv"), index=False)
        print(f"  лучшее на этапе: {top['name']}", flush=True)

    print(f"\nИТОГ: {name_of(best)}", flush=True)
    with open(os.path.join(args.out, "best.txt"), "w") as f:
        f.write(name_of(best) + "\n" + repr(best) + "\n")


if __name__ == "__main__":
    main()
