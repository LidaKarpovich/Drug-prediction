"""
Итоговая сводка финальных прогонов (results/ds8_final): сеть против XGBoost, 3 seed, регрессия дозы и уровни дозы.

    python src/final_summary.py --dir results/ds8_final --data data/ds8_adm24_300.npz --levels data/ds8_dose_levels.npz

Регрессия: у XGBoost классификаторы назначения обучены на одном seed (s42), регрессоры — на трёх (s42, 1, 2);
ансамбль XGBoost = вероятности s42 + средняя доза трёх регрессоров. Ансамбль сети — среднее трёх seed.
Уровни дозы: каждый seed отдельно (среднее ± разброс) и голосование трёх seed.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from bucket_report import BUCKETS, per_drug
from common import get_dose_ok, load_dataset, reg_mask_from_meta
from levels_metrics import level_metrics


def bucket_means(r, rank, cols):
    out = {}
    for lo, hi in BUCKETS + [(1, 10_000)]:
        m = (rank >= lo) & (rank <= hi)
        if m.any():
            for c in cols:
                out[f"{c} {lo}-{min(hi, len(rank))}"] = float(r.loc[m, c].mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--levels", required=True)
    a = ap.parse_args()
    T = a.dir
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)

    # ---------------- регрессия дозы + назначение ----------------
    d = load_dataset(a.data)
    meta = d["meta"]
    y, yr, ok = d["y_class_test"], d["y_reg_test"], get_dose_ok(d, "test")
    reg_mask, _ = reg_mask_from_meta(meta, 0.1)
    rank = np.arange(1, y.shape[1] + 1)

    def load(path):
        z = np.load(path)
        return z["P"], z["R"], z["thr"]

    preds = {}
    nn = [f"{T}/nn_s{s}/test_preds_nn.npz" for s in (1, 2, 3)]
    nn = [p for p in nn if os.path.exists(p)]
    for i, p in enumerate(nn, start=1):
        preds[f"сеть s{i}"] = load(p)
    if len(nn) > 1:
        L = [load(p) for p in nn]
        preds[f"сеть, среднее {len(nn)} seed"] = tuple(np.mean([l[j] for l in L], 0) for j in range(3))
    xp = f"{T}/xgb_s42/test_preds_xgb.npz"
    if os.path.exists(xp):
        P, R, thr = load(xp)
        preds["XGBoost s42"] = (P, R, thr)
        regs = [R] + [load(f"{T}/xgbreg_s{s}/test_preds_xgb.npz")[1] for s in (1, 2)
                      if os.path.exists(f"{T}/xgbreg_s{s}/test_preds_xgb.npz")]
        if len(regs) > 1:
            preds[f"XGBoost, доза — среднее {len(regs)} seed"] = (P, np.mean(regs, 0), thr)
    rows = []
    for name, (P, R, thr) in preds.items():
        r = per_drug(P, R, thr, y, yr, ok, reg_mask)
        rows.append(dict(модель=name, **bucket_means(r, rank, ["auc", "f1_t", "r2"])))
    reg = pd.DataFrame(rows).set_index("модель")
    print("=== Назначение (AUC, F1 с порогами) и регрессия дозы (R²), тест, среднее по препаратам ===")
    print(reg.round(3).T.to_string())
    single = reg[reg.index.str.match(r"сеть s\d")]
    if len(single) > 1:
        print("\nсеть, один запуск: среднее ± разброс по seed — "
              + ", ".join(f"{c}: {single[c].mean():.3f} ± {single[c].std():.3f}"
                          for c in ("auc 1-300", "f1_t 1-300", "r2 1-300")))
    reg.to_csv(f"{T}/summary_regression.csv")

    # ---------------- уровни дозы ----------------
    if not os.path.exists(a.levels):
        return
    z = np.load(a.levels)
    lm = json.loads(str(z["meta_json"]))
    lv, C = z["lvl_test"], lm["n_top"] + 1
    inm = np.array([lm["info"][dr]["in_metric"] for dr in lm["drugs"]])
    lp = {}
    for kind, pat in (("сеть", "lv_nn_s{}"), ("XGBoost", "lv_xgb_s{}")):
        seeds = (1, 2, 3) if kind == "сеть" else (42, 1, 2)
        Ls = [np.load(f"{T}/{pat.format(s)}/test_preds_levels.npz")["L"] for s in seeds
              if os.path.exists(f"{T}/{pat.format(s)}/test_preds_levels.npz")]
        for i, L in enumerate(Ls, start=1):
            lp[f"{kind} s{i}"] = L
        if len(Ls) >= 3:
            lp[f"{kind}, голосование 3 seed"] = np.where(Ls[1] == Ls[2], Ls[1], Ls[0])
    rows, per = [], {}
    for name, L in lp.items():
        s, p = level_metrics(lv, L, inm, C)
        per[name] = p
        row = dict(модель=name, **s)
        for lo, hi in BUCKETS[:3]:
            m = inm & p["level_acc"].notna().values & (rank >= lo) & (rank <= hi)
            row[f"точность {lo}-{hi}"] = float(p["level_acc"][m].mean())
        rows.append(row)
    if rows:
        lvl = pd.DataFrame(rows).set_index("модель")
        print("\n=== Уровень дозы (3 частые дозы + «другая»), тест ===")
        print(lvl.round(3).to_string())
        for kind in ("сеть", "XGBoost"):
            sub = lvl[lvl.index.str.match(rf"{kind} s\d")]
            if len(sub) > 1:
                print(f"{kind}, один запуск: точность {sub.level_acc.mean():.3f} ± {sub.level_acc.std():.3f}")
        lvl.to_csv(f"{T}/summary_levels.csv")


if __name__ == "__main__":
    main()
