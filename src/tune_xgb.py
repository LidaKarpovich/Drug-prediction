"""
Подбор гиперпараметров XGBoost покоординатно (тот же протокол, что sweep.py для сети: покоординатный поиск,
CV 3 фолда по пациентам) — только на обучающих пациентах, тест не используется.

    PYTHONPATH=src python src/tune_xgb.py --data data/ds9nagg_adm24_300.npz --levels data/ds8_dose_levels.npz \
        --out results/xgb_tune

Данные: --patients обучающих пациентов (0 = все) -> --k-folds фолдов по пациентам; внутри обучающей части фолда 10%
пациентов — для early stopping (как в train_xgb.py), оценка — на отложенном фолде.
Препараты: --n-drugs поровну из групп частоты 1–50, 51–150, 151–300 (только входящие и в метрику R², и в метрику
уровней, с >= 300 парами), фиксированный seed. Три независимые «дорожки» — в XGBoost это отдельные модели:
  clf — классификатор назначения, критерий: средний AUC (F1 при пороге, подобранном на ES-части, — для справки);
  reg — регрессор дозы на назначенных с дозой, критерий: средний R²;
  lvl — 4-классовый классификатор уровня дозы, критерий: средний macro-F1 (точность — для справки).
Этапы: структура дерева -> подвыборки -> регуляризация -> скорость обучения; лучшее значение этапа фиксируется.
Результаты дописываются в <out>/results.csv (перезапуск продолжает с места остановки), итог — <out>/best_params.json
в формате --params-json для train_xgb.py / train_levels_xgb.py.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from common import (get_dose_ok, line_buffered_output, load_dataset, make_group_folds, reg_mask_from_meta,
                    subsample_idx, tune_thresholds)

line_buffered_output()

BASE = dict(max_depth=6, min_child_weight=5, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
            reg_lambda=1.0, reg_alpha=0.0)
STAGES = [
    ("дерево", [dict(max_depth=d, min_child_weight=m) for d in (4, 6, 8, 10) for m in (1, 5, 20)]),
    ("подвыборки", [dict(subsample=s, colsample_bytree=c)
                    for s, c in ((0.8, 0.8), (0.6, 0.8), (1.0, 0.8), (0.8, 0.5), (0.8, 0.3))]),
    ("регуляризация", [dict(reg_lambda=l, reg_alpha=a) for l in (1.0, 5.0, 20.0, 50.0, 100.0) for a in (0.0, 1.0)]),
    ("скорость", [dict(learning_rate=r) for r in (0.1, 0.05, 0.03)]),
]
CRIT = {"clf": "auc", "reg": "r2", "lvl": "macro_f1"}


def key(p):
    return json.dumps({k: p[k] for k in sorted(p)}, sort_keys=True)


def booster_params(p, track, n_cls, jobs, seed):
    q = dict(p, tree_method="hist", nthread=jobs, seed=seed, max_bin=256)
    if track == "clf":
        q.update(objective="binary:logistic", eval_metric="logloss")
    elif track == "reg":
        q.update(objective="reg:squarederror", eval_metric="rmse")
    else:
        q.update(objective="multi:softprob", eval_metric="mlogloss", num_class=n_cls)
    return q


def train(q, dtr, des, a):
    return xgb.train(q, dtr, num_boost_round=a.n_estimators, evals=[(des, "es")],
                     early_stopping_rounds=a.es_rounds, verbose_eval=False)


def predict(b, X):
    return b.inplace_predict(X, iteration_range=(0, b.best_iteration + 1))


def evaluate(track, p, S, a):
    """Обучает модели одной дорожки на всех выбранных препаратах во всех фолдах. Метрика — среднее по
    препаратам внутри фолда, затем среднее по фолдам."""
    t0, folds = time.time(), []
    for F in S["folds"]:
        rows = []
        for k in S["drugs"]:
            q = booster_params(p, track, S["n_cls"], a.jobs, a.seed)
            if track == "clf":
                F["dfit"].set_label(S["yc"][F["fit"], k])
                F["des"].set_label(S["yc"][F["es"], k])
                b = train(q, F["dfit"], F["des"], a)
                pe, pv = predict(b, S["X"][F["es"]]), predict(b, S["X"][F["ev"]])
                thr = tune_thresholds(S["yc"][F["es"]][:, [k]], pe[:, None])[0]
                y = S["yc"][F["ev"], k]
                rows.append(dict(auc=roc_auc_score(y, pv), f1=f1_score(y, pv > thr, zero_division=0),
                                 trees=b.best_iteration + 1))
                continue
            if track == "reg":
                y, m = S["yr"][:, k], S["ok"][:, k]
            else:
                y = S["lv"][:, k]
                m = y >= 0
            f, e, v = (F[n][m[F[n]]] for n in ("fit", "es", "ev"))
            dtr = xgb.QuantileDMatrix(S["X"][f], label=y[f], max_bin=256, nthread=a.jobs)
            des = xgb.QuantileDMatrix(S["X"][e], label=y[e], ref=dtr, nthread=a.jobs)
            b = train(q, dtr, des, a)
            pv, yv = predict(b, S["X"][v]), y[v]
            if track == "reg":
                pv = np.clip(pv, 0, None)
                rows.append(dict(r2=1 - ((yv - pv) ** 2).sum() / ((yv - yv.mean()) ** 2).sum(),
                                 trees=b.best_iteration + 1))
            else:
                L = pv.argmax(1)
                rows.append(dict(acc=(L == yv).mean(),
                                 macro_f1=f1_score(yv, L, average="macro", labels=np.unique(yv), zero_division=0),
                                 trees=b.best_iteration + 1))
        folds.append(pd.DataFrame(rows))
    cols = [c for c in folds[0].columns if c != "trees"]
    df = pd.concat(folds)
    out = {c: float(np.mean([x[c].mean() for x in folds])) for c in cols}
    out.update({f"{c}_fold_sd": float(np.std([x[c].mean() for x in folds])) for c in cols})
    out.update(trees_median=float(df["trees"].median()), trees_max=int(df["trees"].max()),
               hit_cap=int((df["trees"] >= a.n_estimators).sum()), seconds=round(time.time() - t0))
    return out


def prepare(a):
    d = load_dataset(a.data)
    meta = d["meta"]
    drugs = meta["top_drugs"]
    reg_mask, _ = reg_mask_from_meta(meta, 0.1)
    z = np.load(a.levels)
    lmeta = json.loads(str(z["meta_json"]))
    assert lmeta["drugs"] == drugs
    in_lvl = np.array([lmeta["info"][dr]["in_metric"] for dr in drugs])
    g = d["groups_train"]
    idx = subsample_idx(g, a.patients)
    g = g[idx]
    S = dict(n_cls=lmeta["n_top"] + 1, X=np.ascontiguousarray(d["X_train"][idx], dtype=np.float32),
             yc=d["y_class_train"][idx].astype(np.float32),
             yr=np.nan_to_num(d["y_reg_train"][idx]).astype(np.float32),
             ok=get_dose_ok(d, "train", idx) == 1, lv=z["lvl_train"][idx])
    del d
    # препараты: поровну из групп частоты; нужны и в метрике R², и в метрике уровней, с достаточным числом пар
    rng = np.random.default_rng(a.seed)
    cand = reg_mask & in_lvl & (S["ok"].sum(0) >= 300) & ((S["lv"] >= 0).sum(0) >= 300)
    sizes = (a.n_drugs - 2 * (a.n_drugs // 3), a.n_drugs // 3, a.n_drugs // 3)
    chosen = []
    for (lo, hi), n in zip(((0, 50), (50, 150), (150, 300)), sizes):
        c = [k for k in range(lo, min(hi, len(drugs))) if cand[k]]
        chosen += sorted(rng.choice(c, size=min(n, len(c)), replace=False).tolist())
    S["drugs"] = chosen
    # фолды по пациентам; внутри обучающей части фолда 10% пациентов — для early stopping (как в train_xgb.py)
    S["folds"] = []
    for tr, ev in make_group_folds(g, a.k_folds, a.seed):
        gss = GroupShuffleSplit(n_splits=1, test_size=0.1, random_state=a.seed)
        f_, e_ = next(gss.split(tr, groups=g[tr]))
        F = dict(fit=np.sort(tr[f_]), es=np.sort(tr[e_]), ev=np.sort(ev))
        F["dfit"] = xgb.QuantileDMatrix(S["X"][F["fit"]], label=np.zeros(len(F["fit"])), max_bin=256,
                                        nthread=a.jobs)
        F["des"] = xgb.QuantileDMatrix(S["X"][F["es"]], label=np.zeros(len(F["es"])), ref=F["dfit"],
                                       nthread=a.jobs)
        S["folds"].append(F)
    print(f"{a.data}: {S['X'].shape[1]} признаков, {len(np.unique(g))} пациентов, {len(idx)} госпитализаций, "
          f"{a.k_folds} фолда | препараты ({len(chosen)}): {[drugs[k] for k in chosen]}")
    return S, [drugs[k] for k in chosen]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--levels", required=True)
    ap.add_argument("--out", default="results/xgb_tune")
    ap.add_argument("--patients", type=int, default=60000, help="0 = все обучающие пациенты")
    ap.add_argument("--n-drugs", type=int, default=50)
    ap.add_argument("--k-folds", type=int, default=3)
    ap.add_argument("--tracks", nargs="+", default=["clf", "reg", "lvl"])
    ap.add_argument("--n-estimators", type=int, default=2000)
    ap.add_argument("--es-rounds", type=int, default=50)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-stages", type=int, default=len(STAGES))
    ap.add_argument("--select-only", action="store_true", help="только выбрать лучшие по results.csv")
    ap.add_argument("--grid", type=int, default=0, help="только первые N конфигураций этапа (для пробного запуска)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.select_only:            # пересчитать best_params.json по уже посчитанным results.csv
        res = pd.read_csv(f"{a.out}/results.csv")
        bp = json.load(open(f"{a.out}/best_params.json")) if os.path.exists(f"{a.out}/best_params.json") else {}
        for track in a.tracks:
            r = res[res["track"] == track]
            if len(r):
                bp[track] = json.loads(r.loc[r[CRIT[track]].idxmax(), "key"])
                print(f"{track}: {len(r)} конфигураций, лучшая {CRIT[track]}={r[CRIT[track]].max():.4f}: {bp[track]}")
        json.dump(bp, open(f"{a.out}/best_params.json", "w"), indent=1, ensure_ascii=False)
        return
    S, names = prepare(a)
    path = f"{a.out}/results.csv"
    res = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()

    def get(track, p, stage):
        nonlocal res
        k = key(p)
        hit = res[(res["track"] == track) & (res["key"] == k)] if len(res) else res
        if len(hit):
            return hit.iloc[0].to_dict()
        m = dict(track=track, stage=stage, key=k, **evaluate(track, p, S, a))
        res = pd.concat([res, pd.DataFrame([m])], ignore_index=True)
        res.to_csv(path, index=False)
        print(f"[{time.strftime('%d.%m %H:%M')}] {track} | {stage} | {k} -> "
              + ", ".join(f"{c}={m[c]:.4f}±{m[c + '_fold_sd']:.4f}" for c in ("auc", "f1", "r2", "acc", "macro_f1")
                          if c in m)
              + f" | деревьев мед. {m['trees_median']:.0f}, в пределе {m['hit_cap']} | {m['seconds']}s")
        return m

    best = {}
    for track in a.tracks:
        cur = dict(BASE)
        for stage, grid in STAGES[:a.max_stages]:
            scores = [(get(track, dict(cur, **g), stage)[CRIT[track]], dict(cur, **g))
                      for g in (grid[:a.grid] if a.grid else grid)]
            sc, cur = max(scores, key=lambda t: t[0])
            print(f"== {track}: после этапа «{stage}» лучшее {CRIT[track]}={sc:.4f}: {key(cur)}")
        old_p = dict(BASE, learning_rate=0.05)
        old = get(track, old_p, "прежние параметры")
        new = get(track, cur, "")
        print(f"== {track}: прежние параметры {CRIT[track]}={old[CRIT[track]]:.4f} -> подобранные "
              f"{new[CRIT[track]]:.4f}")
        # итог — лучшая из ВСЕХ посчитанных конфигураций дорожки (покоординатный путь мог пройти мимо неё)
        r = res[res["track"] == track]
        best[track] = json.loads(r.loc[r[CRIT[track]].idxmax(), "key"])
        print(f"== {track}: итог — лучшая из {len(r)} конфигураций: {CRIT[track]}={r[CRIT[track]].max():.4f} "
              f"{key(best[track])}")
    out = {"clf": best.get("clf"), "reg": best.get("reg"), "lvl": best.get("lvl"), "tuning_drugs": names,
           "patients": a.patients, "k_folds": a.k_folds, "default": dict(BASE, learning_rate=0.05)}
    json.dump(out, open(f"{a.out}/best_params.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
