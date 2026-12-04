"""
Сравнение NN и XGBoost по группам препаратов (по рангу частоты) на финальном тесте.
Нужны предсказания, сохранённые с --save-preds: <dir>/test_preds_nn.npz и <dir>/test_preds_xgb.npz.

    python src/bucket_report.py --data data/ds6_adm24_300.npz --dir results/ds6adm300_full

Пишет <dir>/bucket_report.csv (по группам) и <dir>/per_drug_nn_vs_xgb.csv (по препаратам).
R2 — на назначенных с наблюдённой дозой, только препараты с CV дозы >= 0.1 и >= 20 такими назначениями в test.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import get_dose_ok, load_dataset, reg_mask_from_meta

BUCKETS = [(1, 50), (51, 150), (151, 300), (301, 10_000)]


def per_drug(P, R, thr, y, yr, ok, reg_mask):
    rows = []
    for k in range(y.shape[1]):
        pos = y[:, k] == 1
        pred = P[:, k] > thr[k]
        f1 = 2 * (pred & pos).sum() / max(pred.sum() + pos.sum(), 1)
        auc = roc_auc_score(pos, P[:, k]) if 0 < pos.sum() < len(pos) else np.nan
        r2, m = np.nan, ok[:, k] == 1
        if reg_mask[k] and m.sum() >= 20:
            t, p = yr[m, k], R[m, k]
            r2 = 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()
        rows.append(dict(auc=auc, f1_t=f1, r2=r2))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--min-dose-cv", type=float, default=0.1)
    a = ap.parse_args()
    d = load_dataset(a.data)
    meta = d["meta"]
    drugs = meta["top_drugs"]
    y, yr, ok = d["y_class_test"], d["y_reg_test"], get_dose_ok(d, "test")
    reg_mask, _ = reg_mask_from_meta(meta, a.min_dose_cv)
    res = {}
    for model in ("nn", "xgb"):
        z = np.load(f"{a.dir}/test_preds_{model}.npz")
        res[model] = per_drug(z["P"], z["R"], z["thr"], y, yr, ok, reg_mask)

    pdf = pd.concat({m: r for m, r in res.items()}, axis=1)
    pdf.columns = [f"{met}_{m}" for m, met in pdf.columns]
    pdf.insert(0, "rank", np.arange(1, len(drugs) + 1))
    pdf.insert(1, "freq_train", d["y_class_train"].mean(0))
    pdf.insert(2, "pos_test", y.sum(0).astype(int))
    pdf.index = drugs
    for met in ("auc", "f1_t", "r2"):
        pdf[f"d_{met}"] = pdf[f"{met}_nn"] - pdf[f"{met}_xgb"]
    pdf.to_csv(f"{a.dir}/per_drug_nn_vs_xgb.csv")

    rows = []
    for lo, hi in BUCKETS + [(1, 10_000)]:
        b = pdf[(pdf["rank"] >= lo) & (pdf["rank"] <= hi)]
        if b.empty:
            continue
        row = {"ранги": f"{lo}-{min(hi, len(drugs))}", "препаратов": len(b),
               "частота train": f"{b.freq_train.min():.4f}-{b.freq_train.max():.3f}",
               "назначений в test (медиана)": int(b.pos_test.median())}
        for met in ("auc", "f1_t", "r2"):
            row[f"{met} NN"] = b[f"{met}_nn"].mean()
            row[f"{met} XGB"] = b[f"{met}_xgb"].mean()
            row[f"Δ{met}"] = b[f"d_{met}"].mean()
        row["NN лучше по AUC"] = f"{int((b.d_auc > 0).sum())}/{int(b.d_auc.notna().sum())}"
        row["NN лучше по R2"] = f"{int((b.d_r2 > 0).sum())}/{int(b.d_r2.notna().sum())}"
        rows.append(row)
    out = pd.DataFrame(rows).set_index("ранги")
    out.to_csv(f"{a.dir}/bucket_report.csv")
    pd.set_option("display.width", 250)
    print(out.round(3).T.to_string())
    print(f"\n-> {a.dir}/bucket_report.csv, {a.dir}/per_drug_nn_vs_xgb.csv (Δ = NN − XGBoost)")


if __name__ == "__main__":
    main()
