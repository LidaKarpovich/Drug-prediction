"""Сравнение сети и XGBoost на test по нескольким seed: каждый запуск отдельно, среднее по seed и ансамбль
(усреднённые вероятности и дозы); 95% ДИ и разности — кластерный бутстрэп по пациентам.
    python src/compare_seeds.py --nn nn_n2_s1 nn_n2_s2 --xgb xgbt_s42 xgbt_s1 --B 1000 --out results/ds8_hist/cmp_2seeds.csv
"""
import argparse, sys, time
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from bootstrap_ci import load, avg, AUC, f1_t, r2, H
from common import get_dose_ok, load_dataset, reg_mask_from_meta

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/ds11n2_adm24_300.npz")
ap.add_argument("--nn", nargs="+", required=True)
ap.add_argument("--xgb", nargs="+", required=True)
ap.add_argument("--B", type=int, default=1000)
ap.add_argument("--out", required=True)
a = ap.parse_args()

d = load_dataset(a.data); meta = d["meta"]
y = d["y_class_test"] == 1; yr = np.nan_to_num(d["y_reg_test"]).astype(np.float32)
ok = get_dose_ok(d, "test") == 1
rm, _ = reg_mask_from_meta(meta, 0.1)
ks = np.where(rm & (ok.sum(0) >= 20))[0]; ks = np.array([k for k in ks if yr[ok[:, k], k].var() > 0])
M, t = ok[:, ks].astype(np.float32), yr[:, ks]

nnp = [f"{H}/{r}/test_preds_nn.npz" for r in a.nn]
xp = [f"{H}/{r}/test_preds_xgb.npz" for r in a.xgb]
models = {f"сеть {r}": load(p) for r, p in zip(a.nn, nnp)} | {f"XGB {r}": load(p) for r, p in zip(a.xgb, xp)}
models[f"сеть, ансамбль {len(nnp)}"] = avg(nnp)
models[f"XGB, ансамбль {len(xp)}"] = avg(xp)
aucs = {k: AUC(y, v["P"]) for k, v in models.items()}
preds = {k: v["P"] > v["thr"][None] for k, v in models.items()}
R = {k: v["R"][:, ks] for k, v in models.items()}

def metrics(w):
    m = {}
    for k in models:
        m[(k, "AUC")], m[(k, "F1")], m[(k, "R2")] = aucs[k](w), f1_t(w, y, preds[k]), r2(w, M, t, R[k])
    for met in ("AUC", "F1", "R2"):     # среднее по отдельным запускам
        m[("сеть, среднее по seed", met)] = np.mean([m[(f"сеть {r}", met)] for r in a.nn])
        m[("XGB, среднее по seed", met)] = np.mean([m[(f"XGB {r}", met)] for r in a.xgb])
    return m

full = metrics(np.ones(len(y), np.float32))
_, gi = np.unique(d["groups_test"], return_inverse=True); G = gi.max() + 1
rng = np.random.default_rng(0); reps = []; t0 = time.time()
for b in range(a.B):
    reps.append(metrics(np.bincount(rng.integers(0, G, G), minlength=G).astype(np.float32)[gi]))
    if (b + 1) % 100 == 0:
        print(f"  повтор {b + 1}/{a.B} ({time.time() - t0:.0f} с)", flush=True)
reps = pd.DataFrame(reps)
rows = []
for key, v in full.items():
    lo, hi = np.percentile(reps[key], [2.5, 97.5])
    rows.append(dict(модель=key[0], метрика=key[1], оценка=v, ci_lo=lo, ci_hi=hi))
pairs = [(f"сеть, ансамбль {len(nnp)}", f"XGB, ансамбль {len(xp)}"), ("сеть, среднее по seed", "XGB, среднее по seed")]
for p, q in pairs:
    for met in ("AUC", "F1", "R2"):
        diff = reps[(p, met)] - reps[(q, met)]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append(dict(модель=f"{p} − {q}", метрика=met, оценка=full[(p, met)] - full[(q, met)], ci_lo=lo, ci_hi=hi,
                         p_one_sided=float((diff <= 0).mean())))
out = pd.DataFrame(rows); out.to_csv(a.out, index=False)
print(f"препаратов: AUC/F1 {y.shape[1]}, R2 {len(ks)}")
print(out.round(4).to_string(index=False))
