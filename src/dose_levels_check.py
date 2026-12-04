"""
Быстрая проверка: доза как выбор из стандартных уровней (классификация) вместо регрессии.
Для нескольких частых препаратов с реальным разбросом доз: классы = 3 самые частые дозы + «другая».
Обучение на назначенных с наблюдённой дозой (не больше MAX_TRAIN строк), тест — финальный test ds6.

    python src/dose_levels_check.py
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from xgboost import XGBClassifier

from common import get_dose_ok, inner_split, load_dataset

DRUGS = ["acetaminophen", "oxycodone (immediate release)", "furosemide", "metoprolol tartrate",
         "atorvastatin", "lisinopril", "lorazepam", "insulin"]
MAX_TRAIN, N_TOP, SEED = 80000, 3, 42


def to_class(v, levels):
    """Значение дозы -> класс: индекс ближайшего из top-уровней, если совпадает с ним, иначе «другая»."""
    c = np.full(len(v), len(levels))
    for i, lv in enumerate(levels):
        c[np.abs(v - lv) < 1e-3] = i
    return c


def nearest_class(pred, all_levels, levels):
    """Прогноз регрессии -> ближайший из всех уровней train -> класс."""
    near = all_levels[np.abs(pred[:, None] - all_levels[None, :]).argmin(1)]
    return to_class(near, levels)


def main():
    d = load_dataset("data/ds6_adm24_300.npz")
    meta = d["meta"]
    drugs, names = meta["top_drugs"], meta["feature_names"]
    pos = {f: i for i, f in enumerate(names)}
    Xtr, Xte, g = d["X_train"], d["X_test"], d["groups_train"]
    ytr, yte = d["y_reg_train"], d["y_reg_test"]
    oktr, okte = get_dose_ok(d, "train"), get_dose_ok(d, "test")
    R_xgb = np.load("results/ds6adm300_full/test_preds_xgb.npz")["R"]
    R_nn = np.load("results/ds6_tune/best_s1/test_preds_nn.npz")["R"]
    rng = np.random.default_rng(SEED)
    rows = []
    for dr in DRUGS:
        if dr not in drugs:
            print(f"нет препарата {dr}", flush=True)
            continue
        k = drugs.index(dr)
        tr = np.where(oktr[:, k] == 1)[0]
        if len(tr) > MAX_TRAIN:
            tr = np.sort(rng.choice(tr, MAX_TRAIN, replace=False))
        te = np.where(okte[:, k] == 1)[0]
        vals, cnt = np.unique(np.round(ytr[tr, k], 4), return_counts=True)
        order = np.argsort(-cnt)
        levels = vals[order[:N_TOP]]
        all_levels = vals[cnt >= max(5, 0.005 * len(tr))]
        c_tr, c_te = to_class(ytr[tr, k], levels), to_class(yte[te, k], levels)
        fit, val = inner_split(g[tr], 0.1, SEED)
        p = dict(n_estimators=1500, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                 tree_method="hist", n_jobs=8, random_state=SEED, early_stopping_rounds=40)

        def fit_pred(cols):
            m = XGBClassifier(**p)
            m.fit(Xtr[tr[fit]][:, cols], c_tr[fit], eval_set=[(Xtr[tr[val]][:, cols], c_tr[val])], verbose=False)
            return m.predict(Xte[te][:, cols])

        own = [pos[f] for f in (f"prior_rx_{dr}", f"prior_dose_{dr}") if f in pos]
        preds = {"всегда самая частая": np.zeros(len(te), int),
                 "регрессия XGBoost -> уровень": nearest_class(R_xgb[te, k], all_levels, levels),
                 "регрессия сети -> уровень": nearest_class(R_nn[te, k], all_levels, levels),
                 "классификатор: только прошлая доза": fit_pred(own) if own else np.zeros(len(te), int),
                 "классификатор: все признаки": fit_pred(np.arange(Xtr.shape[1]))}
        row = {"препарат": dr, "n_train": len(tr), "n_test": len(te),
               "уровни (в медианах)": " / ".join(f"{v:g}" for v in levels),
               "доля «другая»": round(float((c_te == len(levels)).mean()), 3)}
        for name, pr in preds.items():
            row[f"acc: {name}"] = round(float((pr == c_te).mean()), 3)
        row["macroF1: всегда самая частая"] = round(f1_score(c_te, preds["всегда самая частая"], average="macro"), 3)
        row["macroF1: классификатор: все признаки"] = round(f1_score(c_te, preds["классификатор: все признаки"], average="macro"), 3)
        rows.append(row)
        print(pd.Series(row).to_string(), "\n", flush=True)
    out = pd.DataFrame(rows).set_index("препарат")
    out.to_csv("results/ds6_tune/dose_levels_check.csv")
    pd.set_option("display.width", 250)
    print(out[[c for c in out.columns if c.startswith("acc")]].T.to_string())


if __name__ == "__main__":
    sys.exit(main())
