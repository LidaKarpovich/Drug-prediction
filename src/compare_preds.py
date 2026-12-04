"""
Сравнение нескольких моделей по сохранённым предсказаниям на test (--save-preds) по группам частоты препаратов.

    python src/compare_preds.py --data data/ds6_adm24_300.npz \
        xgb=results/ds6adm300_full/test_preds_xgb.npz \
        skip=results/ds6_tune/skip/test_preds_nn.npz \
        ens=results/a/test_preds_nn.npz,results/b/test_preds_nn.npz        # через запятую — усреднение (ансамбль)

Для ансамбля вероятности и дозы усредняются, пороги F1 — среднее порогов участников (приближение: каждый
порог подобран на внутреннем val своей модели). Первая модель в списке — опорная, Δ считается относительно неё.
"""
import argparse

import numpy as np
import pandas as pd

from bucket_report import BUCKETS, per_drug
from common import get_dose_ok, load_dataset, reg_mask_from_meta


def load(paths):
    zs = [np.load(p) for p in paths.split(",")]
    return (np.mean([z["P"] for z in zs], 0), np.mean([z["R"] for z in zs], 0), np.mean([z["thr"] for z in zs], 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--min-dose-cv", type=float, default=0.1)
    ap.add_argument("--out", default=None, help="csv с таблицей")
    ap.add_argument("models", nargs="+", help="имя=путь[,путь...]")
    a = ap.parse_args()
    d = load_dataset(a.data)
    meta = d["meta"]
    y, yr, ok = d["y_class_test"], d["y_reg_test"], get_dose_ok(d, "test")
    reg_mask, _ = reg_mask_from_meta(meta, a.min_dose_cv)
    rank = np.arange(1, y.shape[1] + 1)
    res = {}
    for spec in a.models:
        name, paths = spec.split("=", 1)
        res[name] = per_drug(*load(paths), y, yr, ok, reg_mask)
    ref = next(iter(res))
    rows = []
    for name, r in res.items():
        row = {"модель": name}
        for lo, hi in BUCKETS + [(1, 10_000)]:
            m = (rank >= lo) & (rank <= hi)
            if not m.any():
                continue
            tag = f"{lo}-{min(hi, len(rank))}"
            for met in ("auc", "f1_t", "r2"):
                row[f"{met} {tag}"] = r.loc[m, met].mean()
        d_auc, d_r2 = r["auc"] - res[ref]["auc"], r["r2"] - res[ref]["r2"]
        row[f"AUC лучше {ref}"] = f"{int((d_auc > 0).sum())}/{int(d_auc.notna().sum())}"
        row[f"R2 лучше {ref}"] = f"{int((d_r2 > 0).sum())}/{int(d_r2.notna().sum())}"
        rows.append(row)
    out = pd.DataFrame(rows).set_index("модель")
    cols = [c for met in ("auc", "f1_t", "r2") for c in out.columns if c.startswith(met + " ")] + list(out.columns[-2:])
    out = out[cols]
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print(out.round(3).T.to_string())
    if a.out:
        out.to_csv(a.out)


if __name__ == "__main__":
    main()
