"""
Простые правила «как в прошлый раз» — клинический ориентир без обучения (только пороги F1 по train).

    python src/rule_baseline.py --data data/ds8_adm24_300.npz --levels data/ds8_dose_levels.npz

Назначение (оценка для препарата k):
  last      — давали в самую свежую прошлую госпитализацию (0/1);
  history   — [в последней прошлой] + [хоть в одной из 5 прошлых] + [домашний препарат по сверке в приёмном]
              + [назначен в приёмном до поступления] + [выдан в приёмном] (0..5).
Доза: доза препарата в самой свежей прошлой госпитализации, где его давали (медиана за ту госпитализацию, в шкале
метки: / медиана train, обрезка как у метки); если не давали — средняя доза препарата на train.
Уровень дозы: уровень первой дозы в самой свежей прошлой госпитализации, где он определён; иначе самый частый.
Метрики — как у моделей (macro по препаратам), плюс разбиение «препарат был в прошлых госпитализациях / новый».
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import reg_mask_from_meta, tune_thresholds
from levels_metrics import level_metrics

L = 5


def r2_macro(yr, R, ok, rm, sub=None):
    v = []
    for k in range(yr.shape[1]):
        m = ok[:, k] if sub is None else ok[:, k] & sub[:, k]
        if rm[k] and m.sum() >= 20 and yr[m, k].var() > 0:
            t = yr[m, k]
            v.append(1 - ((t - R[m, k]) ** 2).sum() / ((t - t.mean()) ** 2).sum())
    return float(np.mean(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--levels", required=True)
    ap.add_argument("--out", default="results/ds8_hist/rule_baseline.csv")
    a = ap.parse_args()
    z = np.load(a.data)
    meta = json.loads(str(z["meta_json"]))
    drugs, fn = meta["top_drugs"], meta["feature_names"]
    K = len(drugs)
    col = {f: i for i, f in enumerate(fn)}
    hrx, hdose = z["hist_rx"], np.expm1(z["hist_dose"].astype(np.float32))
    med = np.array([meta["dose_info"][d]["median"] for d in drugs], np.float32)
    cap = np.array([meta["dose_info"][d]["cap"] for d in drugs], np.float32)

    zl = np.load(a.levels)
    lmeta = json.loads(str(zl["meta_json"]))
    in_metric = np.array([lmeta["info"][d]["in_metric"] for d in drugs])
    pos = {h: i for i, h in enumerate(z["hadm_all"])}
    lvl_all = np.full((len(z["hadm_all"]), K), -1, np.int8)
    for s in ("train", "test"):
        lvl_all[[pos[h] for h in z[f"hadm_{s}"]]] = zl[f"lvl_{s}"]

    def scores(split):
        X = z[f"X_{split}"]
        hi = z[f"hist_idx_{split}"][:, :L]
        n = len(hi)
        last = np.zeros((n, K), np.float32)
        anyp = np.zeros((n, K), np.float32)
        dose = np.full((n, K), np.nan, np.float32)
        lev = np.full((n, K), -1, np.int8)
        for j in range(L - 1, -1, -1):                       # от старых к свежим: свежая перезаписывает
            v = hi[:, j]
            h = v >= 0
            r = hrx[v[h]] == 1
            anyp[h] = np.maximum(anyp[h], r)
            dd = dose[h]
            dd[r] = (np.clip(hdose[v[h]], 0, cap[None]) / med[None])[r]
            dose[h] = dd
            ll = lev[h]
            lv = lvl_all[v[h]]
            ll[lv >= 0] = lv[lv >= 0]
            lev[h] = ll
        h0 = hi[:, 0] >= 0
        last[h0] = hrx[hi[h0, 0]]
        extra = np.zeros((n, K), np.float32)
        for k, d in enumerate(drugs):
            for p in ("home_", "pre_rx_", "ed_given_"):
                c = col.get(p + d)
                if c is not None:
                    x = X[:, c]
                    extra[:, k] += x > x.min()
        del X
        return dict(last=last, history=last + anyp + extra), dose, lev, anyp > 0

    yc_tr = z["y_class_train"]
    S_tr, _, _, _ = scores("train")
    thr = {k: tune_thresholds(yc_tr, v) for k, v in S_tr.items()}
    del S_tr, yc_tr
    yc, yr, ok = z["y_class_test"], z["y_reg_test"], z["dose_ok_test"] == 1
    S, dose, lev, was = scores("test")
    rm, _ = reg_mask_from_meta(meta, 0.1)
    ok_tr = z["dose_ok_train"] == 1
    yr_tr = z["y_reg_train"]
    mean_tr = np.array([yr_tr[ok_tr[:, k], k].mean() if ok_tr[:, k].any() else 1.0 for k in range(K)], np.float32)
    R = np.where(np.isnan(dose), mean_tr[None], dose)
    lev = np.where(lev >= 0, lev, 0).astype(np.int8)

    rows = []
    for name, P in S.items():
        auc = [roc_auc_score(yc[:, k], P[:, k]) for k in range(K) if 0 < yc[:, k].sum() < len(yc)]
        pred = P > thr[name][None]
        tp, fp, fn_ = (pred & (yc == 1)).sum(0), (pred & (yc == 0)).sum(0), (~pred & (yc == 1)).sum(0)
        f1 = np.where(2 * tp + fp + fn_ > 0, 2 * tp / np.maximum(2 * tp + fp + fn_, 1), 0).mean()
        rows.append(dict(rule=f"назначение: {name}", auc=np.mean(auc), f1_t=f1))
    rows.append(dict(rule="доза: прошлая доза, иначе средняя", r2=r2_macro(yr, R, ok, rm),
                     r2_was=r2_macro(yr, R, ok, rm, was), r2_new=r2_macro(yr, R, ok, rm, ~was)))
    rows.append(dict(rule="доза: всегда средняя (train)", r2=r2_macro(yr, np.broadcast_to(mean_tr, yr.shape), ok, rm)))
    C = int(zl["lvl_test"].max()) + 1
    lv_te = zl["lvl_test"]
    lm, per = level_metrics(lv_te, lev, in_metric, C)
    sel = in_metric & per["level_acc"].notna().values
    accw = [((lv_te[:, k] == lev[:, k]) & (lv_te[:, k] >= 0) & was[:, k]).sum() / max(((lv_te[:, k] >= 0) & was[:, k]).sum(), 1)
            for k in np.where(sel)[0] if ((lv_te[:, k] >= 0) & was[:, k]).sum() >= 30]
    accn = [((lv_te[:, k] == lev[:, k]) & (lv_te[:, k] >= 0) & ~was[:, k]).sum() / max(((lv_te[:, k] >= 0) & ~was[:, k]).sum(), 1)
            for k in np.where(sel)[0] if ((lv_te[:, k] >= 0) & ~was[:, k]).sum() >= 30]
    rows.append(dict(rule="уровень: прошлый уровень, иначе самый частый", level_acc=lm["level_acc"],
                     level_f1=lm["level_f1"], level_acc_was=np.mean(accw), level_acc_new=np.mean(accn),
                     mode_acc=lm["mode_acc"], mode_f1=lm["mode_f1"]))
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    pd.set_option("display.width", 200)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
