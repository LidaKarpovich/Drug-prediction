"""
95% доверительные интервалы и парные разности метрик на тесте — кластерный бутстреп по пациентам.

    python src/bootstrap_ci.py --data data/ds11_adm24_300.npz --levels data/ds8_dose_levels.npz --B 1000

Пациент (groups_test = subject_id) входит в повторную выборку целиком со всеми своими госпитализациями; вместо
перевыборки строк используются веса w = сколько раз пациент вытянут. Набор препаратов в каждой метрике фиксирован
по полному тесту (как в основных таблицах). Метрики — макро по препаратам:
  AUC (с учётом ничьих), F1_t (пороги из train/val, фиксированы), R² дозы (препараты с CV дозы >= 0.1 и >= 20 пар),
  точность и macro-F1 уровня дозы (препараты in_metric с >= 30 пар).
Вывод: оценка на полном тесте, 2.5–97.5 перцентили, для разностей — доля повторов с разностью <= 0 (одностор. p).
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from common import get_dose_ok, load_dataset, reg_mask_from_meta

H = "results/ds8_hist"
F = "results/ds8_final"


def load(path):
    z = np.load(path)
    return {k: z[k].astype(np.float32) if k != "L" else z[k] for k in z.files}


def avg(paths, keys=("P", "R", "thr")):
    zs = [load(p) for p in paths]
    return {k: np.mean([z[k] for z in zs], 0) for k in keys if all(k in z for z in zs)}


def vote(paths):
    """Голосование по уровням: самый частый класс; ничья -> прогноз первой модели."""
    Ls = np.stack([np.load(p)["L"] for p in paths])
    C = int(Ls.max()) + 1
    cnt = np.stack([(Ls == c).sum(0) for c in range(C)])
    out = cnt.argmax(0).astype(np.int8)
    top = cnt.max(0)
    tie = (cnt == top[None]).sum(0) > 1
    out[tie] = Ls[0][tie]
    return out


class AUC:
    """Макро-AUC с весами строк: порядок, группы ничьих и метки предвычислены один раз на модель."""

    def __init__(self, y, P):
        n, K = P.shape
        self.order = np.argsort(P, axis=0, kind="stable")
        Ps = np.take_along_axis(P, self.order, 0)
        self.ys = np.take_along_axis(y, self.order, 0).astype(np.float32)
        new = np.ones_like(Ps, bool)
        new[1:] = Ps[1:] != Ps[:-1]
        gid = np.cumsum(new, 0) - 1                                  # номер группы ничьих внутри препарата
        ng = gid[-1] + 1
        self.off = np.concatenate([[0], np.cumsum(ng)[:-1]])
        self.gid = (gid + self.off[None]).astype(np.int64)
        self.ng_total = int(ng.sum())
        self.drug_of_group = np.repeat(np.arange(K), ng)
        self.ok = (y.sum(0) > 0) & (y.sum(0) < n)

    def __call__(self, w):
        ws = w[self.order]
        pw = ws * self.ys
        nw = ws - pw
        neg_g = np.bincount(self.gid.ravel(), nw.ravel(), minlength=self.ng_total)
        cum = np.cumsum(neg_g) - neg_g                               # отриц. ниже группы (глобально)
        base = cum[self.off]                                         # ... минус всё до начала препарата
        below = cum - base[self.drug_of_group] + 0.5 * neg_g
        num = (pw * below[self.gid]).sum(0)
        P_, N_ = pw.sum(0), nw.sum(0)
        auc = num / np.maximum(P_ * N_, 1e-12)
        return float(auc[self.ok].mean())


def f1_t(w, y, pred):
    tp = w @ (pred & y)
    fp = w @ (pred & ~y)
    fn = w @ (~pred & y)
    return float(np.where(2 * tp + fp + fn > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), 0).mean())


def r2(w, M, t, R):
    Sw, St, Stt = w @ M, w @ (M * t), w @ (M * t * t)
    Se = w @ (M * (t - R) ** 2)
    sst = Stt - St ** 2 / np.maximum(Sw, 1e-12)
    # в повторе у редкого препарата все вытянутые дозы могут совпасть (sst = 0) -> R² не определён, препарат
    # в этом повторе пропускается (одинаково для всех моделей, т.к. sst от модели не зависит)
    good = sst > 1e-6 * np.maximum(Sw, 1e-12)
    return float((1 - Se[good] / sst[good]).mean())


def level(w, M, t, L, C):
    acc = (w @ (M & (t == L))) / np.maximum(w @ M, 1e-12)
    f1s, present = [], []
    for c in range(C):
        T, Pp = M & (t == c), M & (L == c)
        tp, fp, fn = w @ (T & Pp), w @ (~T & Pp), w @ (T & ~Pp)
        f1s.append(np.where(tp > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), 0))
        present.append(w @ T > 0)
    f1s, present = np.stack(f1s), np.stack(present)
    mf1 = (f1s * present).sum(0) / np.maximum(present.sum(0), 1)
    return float(acc.mean()), float(mf1.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--levels", required=True)
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=f"{H}/bootstrap_ci.csv")
    a = ap.parse_args()

    d = load_dataset(a.data)
    meta = d["meta"]
    y = d["y_class_test"] == 1
    yr = np.nan_to_num(d["y_reg_test"]).astype(np.float32)
    ok = get_dose_ok(d, "test") == 1
    rm, _ = reg_mask_from_meta(meta, 0.1)
    ks_r = np.where(rm & (ok.sum(0) >= 20))[0]
    ks_r = np.array([k for k in ks_r if yr[ok[:, k], k].var() > 0])
    Mr, tr = ok[:, ks_r].astype(np.float32), yr[:, ks_r]

    z = np.load(a.levels)
    lmeta = json.loads(str(z["meta_json"]))
    lv = z["lvl_test"]
    in_metric = np.array([lmeta["info"][dr]["in_metric"] for dr in meta["top_drugs"]])
    ks_l = np.where(in_metric & ((lv >= 0).sum(0) >= 30))[0]
    Ml, tl = lv[:, ks_l] >= 0, lv[:, ks_l]
    C = int(lv.max()) + 1

    # ---------- модели ----------
    np3 = [f"{H}/nn_hist_np_s{s}/test_preds_nn.npz" for s in (1, 2, 3)]
    xf = f"{H}/xgbn_full_s42/test_preds_xgb.npz"
    xregs = [xf] + [f"{H}/xgbn_reg_s{s}/test_preds_xgb.npz" for s in (1, 2)]
    cls = {"сеть, 1 запуск": load(np3[0]), "сеть, ансамбль 3 seed": avg(np3),
           "XGBoost ds8": load(f"{F}/xgb_s42/test_preds_xgb.npz")}
    if os.path.exists(xf):
        cls["XGBoost история+эпикризы"] = load(xf)
    dose = {k: v["R"] for k, v in cls.items()}
    xr = [p for p in xregs if os.path.exists(p)] or [f"{H}/xgbnotes_reg/test_preds_xgb.npz"]
    dose["XGBoost история+эпикризы, доза"] = avg(xr, ("R",))["R"]
    dose["сеть анс. + XGBoost (доза)"] = (dose["сеть, ансамбль 3 seed"] + dose["XGBoost история+эпикризы, доза"]) / 2
    lvp = [f"{H}/lv_nn_hist_np_s{s}/test_preds_levels.npz" for s in (1, 2, 3)]
    lx = [f"{H}/lv_xgbnotes_s{s}/test_preds_levels.npz" for s in (42, 1, 2)]
    lx = [p for p in lx if os.path.exists(p)]
    levels = {"уровни: сеть, 1 запуск": np.load(lvp[0])["L"], "уровни: сеть, голос. 3 seed": vote(lvp),
              "уровни: XGBoost, 1 запуск": np.load(lx[0])["L"]}
    if len(lx) == 3:
        levels["уровни: XGBoost, голос. 3 seed"] = vote(lx)
    xg = "XGBoost история+эпикризы" if "XGBoost история+эпикризы" in cls else "XGBoost ds8"
    pairs = [("сеть, ансамбль 3 seed", xg), ("сеть, 1 запуск", xg)]
    dpairs = [("сеть, ансамбль 3 seed", "XGBoost история+эпикризы, доза"),
              ("сеть, 1 запуск", "XGBoost история+эпикризы, доза"),
              ("сеть анс. + XGBoost (доза)", "XGBoost история+эпикризы, доза")]
    lpairs = [("уровни: сеть, голос. 3 seed", "уровни: XGBoost, голос. 3 seed" if len(lx) == 3 else
               "уровни: XGBoost, 1 запуск"), ("уровни: сеть, 1 запуск", "уровни: XGBoost, 1 запуск")]
    print("модели:", list(cls), list(dose), list(levels), flush=True)

    aucs = {k: AUC(y, v["P"]) for k, v in cls.items()}
    preds = {k: v["P"] > v["thr"][None] for k, v in cls.items()}
    Rr = {k: v[:, ks_r] for k, v in dose.items()}
    Ll = {k: v[:, ks_l] for k, v in levels.items()}

    def metrics(w):
        m = {}
        for k in cls:
            m[(k, "AUC")] = aucs[k](w)
            m[(k, "F1_t")] = f1_t(w, y, preds[k])
        for k in dose:
            m[(k, "R2")] = r2(w, Mr, tr, Rr[k])
        for k in levels:
            m[(k, "точность уровня")], m[(k, "macro-F1 уровня")] = level(w, Ml, tl, Ll[k], C)
        return m

    full = metrics(np.ones(len(y), np.float32))
    g = d["groups_test"]
    _, gi = np.unique(g, return_inverse=True)
    G = gi.max() + 1
    rng = np.random.default_rng(a.seed)
    reps = []
    for b in range(a.B):
        cnt = np.bincount(rng.integers(0, G, G), minlength=G).astype(np.float32)
        reps.append(metrics(cnt[gi]))
        if (b + 1) % 50 == 0:
            print(f"  повтор {b + 1}/{a.B}", flush=True)
    reps = pd.DataFrame(reps)

    rows = []
    for key, v in full.items():
        lo, hi = np.percentile(reps[key], [2.5, 97.5])
        rows.append(dict(модель=key[0], метрика=key[1], оценка=v, ci_lo=lo, ci_hi=hi))
    for a_, b_, mets in [(p, q, ("AUC", "F1_t", "R2")) for p, q in pairs] + \
                        [(p, q, ("R2",)) for p, q in dpairs] + \
                        [(p, q, ("точность уровня", "macro-F1 уровня")) for p, q in lpairs]:
        for mt in mets:
            if (a_, mt) not in full or (b_, mt) not in full:
                continue
            diff = reps[(a_, mt)] - reps[(b_, mt)]
            lo, hi = np.percentile(diff, [2.5, 97.5])
            rows.append(dict(модель=f"{a_} − {b_}", метрика=mt, оценка=full[(a_, mt)] - full[(b_, mt)],
                             ci_lo=lo, ci_hi=hi, p_one_sided=float((diff <= 0).mean())))
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    pd.set_option("display.width", 200)
    print(f"\nкластерный бутстреп по пациентам: {G} пациентов, {len(y)} госпитализаций, B={a.B}; "
          f"препаратов: AUC/F1 {y.shape[1]}, R² {len(ks_r)}, уровни {len(ks_l)}")
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
