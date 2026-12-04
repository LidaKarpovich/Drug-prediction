"""
XGBoost-baseline для задачи «уровень дозы»: по препарату отдельный многоклассовый классификатор на назначенных
с известным уровнем (метки — src/build_dose_levels.py). Тот же внутренний val, что у сети (ранняя остановка).

    python src/train_levels_xgb.py --data data/ds6_adm24_300.npz --levels data/ds6_dose_levels.npz --out results/ds6_levels/xgb

Пишет <out>/test_metrics.csv, per_drug.csv, test_preds_levels.npz (L — класс уровня, -1 где не считалось).
Назначение препаратов здесь не обучается (оно не меняется, см. train_xgb.py).
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from common import inner_split, line_buffered_output, load_dataset
from levels_metrics import level_metrics

line_buffered_output()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--levels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--n-estimators", type=int, default=2000)
    ap.add_argument("--es-rounds", type=int, default=50)
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--min-child-weight", type=float, default=5.0)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--params-json", help="подобранные параметры (best_params.json из src/tune_xgb.py, ключ lvl)")
    ap.add_argument("--all-drugs", action="store_true", help="считать и препараты вне метрики дозы")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    d = load_dataset(a.data)
    drugs = d["meta"]["top_drugs"]
    z = np.load(a.levels, allow_pickle=False)
    lmeta = json.loads(str(z["meta_json"]))
    assert lmeta["drugs"] == drugs
    C = lmeta["n_top"] + 1
    in_metric = np.array([lmeta["info"][dr]["in_metric"] for dr in drugs])
    lv_tr, lv_te = z["lvl_train"], z["lvl_test"]
    Xtr, Xte = d["X_train"], d["X_test"]
    fit, val = inner_split(d["groups_train"], a.val_frac, a.seed * 100)
    is_fit = np.zeros(len(Xtr), bool)
    is_fit[fit] = True

    pred = np.full(lv_te.shape, -1, np.int8)
    ckpt = f"{a.out}/pred_partial.npy"
    done = set()
    if os.path.exists(ckpt):
        pred = np.load(ckpt)
        done = set(json.load(open(f"{a.out}/done.json")))
    todo = [k for k in range(len(drugs)) if (a.all_drugs or in_metric[k]) and k not in done]
    print(f"препаратов к обучению: {len(todo)} (готово {len(done)}) | {C} классов | fit {len(fit)} / val {len(val)}")
    t0 = time.time()
    for j, k in enumerate(todo, start=1):
        has = lv_tr[:, k] >= 0
        f, v = np.where(has & is_fit)[0], np.where(has & ~is_fit)[0]
        te = np.where(lv_te[:, k] >= 0)[0]
        classes = np.unique(lv_tr[f, k])
        if len(classes) < 2 or len(te) == 0:
            pred[te, k] = classes[0] if len(classes) else 0
        else:
            remap = {c: i for i, c in enumerate(classes)}
            yf = np.array([remap[c] for c in lv_tr[f, k]])
            vmask = np.isin(lv_tr[v, k], classes)
            v = v[vmask]
            if a.params_json:
                p = dict(n_estimators=a.n_estimators, tree_method="hist", n_jobs=a.jobs, random_state=a.seed,
                         **json.load(open(a.params_json))["lvl"])
            else:
                p = dict(n_estimators=a.n_estimators, max_depth=a.max_depth, learning_rate=a.lr, subsample=0.8,
                         colsample_bytree=0.8, min_child_weight=a.min_child_weight, reg_lambda=1.0,
                         tree_method="hist", n_jobs=a.jobs, random_state=a.seed)
            if len(v) >= 20:
                clf = XGBClassifier(early_stopping_rounds=a.es_rounds, **p)
                clf.fit(Xtr[f], yf, eval_set=[(Xtr[v], np.array([remap[c] for c in lv_tr[v, k]]))], verbose=False)
            else:
                clf = XGBClassifier(**dict(p, n_estimators=min(a.n_estimators, 300)))
                clf.fit(Xtr[f], yf)
            pred[te, k] = classes[clf.predict(Xte[te])]
        done.add(k)
        if j % 5 == 0 or j == len(todo):
            np.save(ckpt, pred)
            json.dump(sorted(int(x) for x in done), open(f"{a.out}/done.json", "w"))
            print(f"  препарат {j}/{len(todo)} | {time.time() - t0:.0f}s | {time.strftime('%H:%M:%S')}")

    lm, per = level_metrics(lv_te, pred, in_metric, C)
    m = dict(model="xgb_levels", **lm)
    pd.DataFrame([m]).set_index("model").to_csv(f"{a.out}/test_metrics.csv")
    per.insert(0, "drug", drugs)
    per.to_csv(f"{a.out}/per_drug.csv", index=False)
    np.savez_compressed(f"{a.out}/test_preds_levels.npz", L=pred)
    print("\nМетрики на test:")
    print(pd.Series(m).to_string())


if __name__ == "__main__":
    main()
