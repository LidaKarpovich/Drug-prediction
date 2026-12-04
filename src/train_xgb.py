"""
XGBoost baseline на MIMIC-IV — отдельный процесс БЕЗ torch.

Почему отдельно: на macOS torch и xgboost приносят две разные копии OpenMP,
и XGBoost в одном процессе с torch зависает или падает с segmentation fault.
Здесь torch не импортируется, поэтому XGBoost можно запускать многопоточно.

Подвыборка пациентов, фолды GroupKFold, внутренний val и метрики берутся из common.py —
они совпадают с train_nn.py, так что строки двух скриптов напрямую сравнимы.

Что изменилось: раньше было фиксированно 300 деревьев глубины 4 — при lr 0.05 этого мало.
Теперь деревьев до --n-estimators, их число выбирается early stopping на внутреннем val
(тот же кусок пациентов, что у нейросети), и на нём же подбирается порог на препарат.
Старое поведение: --val-frac 0 --n-estimators 300 --max-depth 4.

Пример (те же --data/--seeds/--patients/--val-frac/--out, что и у train_nn.py; из корня проекта):
    python src/train_xgb.py --data data/ds4_adm24.npz --seeds 42 --patients 0 --out results/ds4adm_full

Результаты в папке --out: xgb_cv_raw.csv, all_cv_summary.csv (нейросети + XGBoost, если
            там же есть cv_raw.csv), xgb_test_metrics.csv, xgb_test_r2_per_drug.csv, xgb_top_features.csv
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from common import (Progress, compute_metrics, fmt_metrics, get_dose_ok, inner_split, line_buffered_output,
                          load_dataset, load_done, make_group_folds, ref_idx_from_meta, reg_mask_from_meta, subsample_idx,
                          summarize, tune_thresholds)

line_buffered_output()
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)

MIN_POS_FOR_ES = 50     # меньше назначенных во внутреннем val -> регрессор без early stopping


def training_arrays(d, idx):
    """Avoid duplicating the full feature matrix when all training patients are selected.

    The fitting code does not mutate these arrays. Discard dataset references after taking the
    required rows, so a subset also does not retain the unused full training matrix in memory.
    """
    all_rows = len(idx) == len(d["X_train"]) and np.array_equal(idx, np.arange(len(idx)))
    result = []
    for key in ("X_train", "y_class_train", "y_reg_train"):
        value = d[key] if all_rows else d[key][idx]
        result.append(np.ascontiguousarray(value, dtype=np.float32))
        d[key] = None
    return tuple(result)


def xgb_params(args, seed, kind="clf"):
    """kind: clf / reg. С --params-json — подобранные параметры (src/tune_xgb.py) для своего типа модели."""
    if getattr(args, "params_json", None):
        tuned = json.load(open(args.params_json))[kind]
        return dict(n_estimators=args.n_estimators, tree_method="hist", n_jobs=args.jobs, random_state=seed,
                    **tuned)
    return dict(n_estimators=args.n_estimators, max_depth=args.max_depth, learning_rate=args.lr,
                subsample=0.8, colsample_bytree=0.8, min_child_weight=args.min_child_weight,
                reg_lambda=1.0, tree_method="hist", n_jobs=args.jobs, random_state=seed)


def xgb_fit_predict(Xfit, ycfit, yrfit, okfit, Xval, ycval, yrval, okval, Xev, seed, args, return_models=False):
    """По препарату: бинарный классификатор на всех + регрессор только на назначенных.
    Если внутренний val не пуст — early stopping по нему."""
    from xgboost import XGBClassifier, XGBRegressor
    K = ycfit.shape[1]
    has_val = Xval is not None and len(Xval) > 0
    P = np.zeros((len(Xev), K), dtype=np.float32)
    R = np.zeros((len(Xev), K), dtype=np.float32)
    Pv = np.zeros((len(Xval), K), dtype=np.float32) if has_val else None
    regs, n_trees = [], []
    t0 = time.time()
    for k in range(K):
        p = xgb_params(args, seed)
        pr = xgb_params(args, seed, "reg")
        if ycfit[:, k].min() == ycfit[:, k].max():   # в обучающей части одни нули (или единицы): учить нечего
            P[:, k] = ycfit[0, k]
            if has_val:
                Pv[:, k] = ycfit[0, k]
            if return_models:
                regs.append(None)
            n_trees.append((None, None))
            print(f"    препарат {k + 1}: в обучающей части все метки = {ycfit[0, k]:.0f}, вероятность — константа")
            continue
        if getattr(args, "reg_only", False):    # только регрессоры доз: вероятность — частота на train
            clf = None
            P[:, k] = ycfit[:, k].mean()
            if has_val:
                Pv[:, k] = ycfit[:, k].mean()
        elif has_val:
            clf = XGBClassifier(eval_metric="logloss", early_stopping_rounds=args.es_rounds, **p)
            clf.fit(Xfit, ycfit[:, k], eval_set=[(Xval, ycval[:, k])], verbose=False)
            Pv[:, k] = clf.predict_proba(Xval)[:, 1]
        else:
            clf = XGBClassifier(eval_metric="logloss", **p)
            clf.fit(Xfit, ycfit[:, k])
        if clf is not None:
            P[:, k] = clf.predict_proba(Xev)[:, 1]

        pos = okfit[:, k] == 1                     # назначен и доза наблюдалась
        pos_v = (okval[:, k] == 1) if has_val else None
        if has_val and pos_v.sum() >= MIN_POS_FOR_ES:
            reg = XGBRegressor(early_stopping_rounds=args.es_rounds, **pr)
            reg.fit(Xfit[pos], yrfit[pos, k], eval_set=[(Xval[pos_v], yrval[pos_v, k])], verbose=False)
        else:
            reg = XGBRegressor(**dict(pr, n_estimators=min(args.n_estimators, 300)))
            reg.fit(Xfit[pos], yrfit[pos, k])
        R[:, k] = np.clip(reg.predict(Xev), 0, None)
        if return_models:
            regs.append(reg)
        n_trees.append((getattr(clf, "best_iteration", None), getattr(reg, "best_iteration", None)))
        if (k + 1) % 5 == 0 or k + 1 == K:
            print(f"    препарат {k + 1}/{K} | {time.time() - t0:.0f}s | {time.strftime('%H:%M:%S')}")
    D = R * (P > 0.5)
    thr = tune_thresholds(ycval, Pv) if has_val else None
    cl_trees = [c for c, _ in n_trees if c is not None]
    if cl_trees:
        print(f"    деревьев (классификаторы, early stopping): медиана {int(np.median(cl_trees)) + 1}, "
              f"min {min(cl_trees) + 1}, max {max(cl_trees) + 1}")
    out = (P, D, R, thr)
    return out + (regs,) if return_models else out


def split_xy(X, yc, yr, ok, groups, frac, inner_seed):
    fit, val = inner_split(groups, frac, inner_seed)
    return (X[fit], yc[fit], yr[fit], ok[fit]), (X[val], yc[val], yr[val], ok[val])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ds4_adm24.npz")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--patients", type=int, default=20000)
    ap.add_argument("--k-folds", type=int, default=5, help="0 = без кросс-валидации, только финальный тест")
    ap.add_argument("--save-preds", action="store_true", help="сохранить предсказания на test (test_preds_xgb.npz)")
    ap.add_argument("--min-dose-cv", type=float, default=0.1)
    ap.add_argument("--val-frac", type=float, default=0.1,
                    help="внутренний val (как в train_nn.py): early stopping + пороги; 0 = выкл")
    ap.add_argument("--n-estimators", type=int, default=2000, help="максимум деревьев (при early stopping)")
    ap.add_argument("--es-rounds", type=int, default=50)
    ap.add_argument("--reg-only", action="store_true",
                    help="обучать только регрессоры доз (метрики назначения при этом не имеют смысла)")
    ap.add_argument("--max-depth", type=int, default=6)
    ap.add_argument("--min-child-weight", type=float, default=5.0)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--jobs", type=int, default=-1, help="потоки XGBoost (-1 = все ядра)")
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--params-json", help="подобранные параметры (best_params.json из src/tune_xgb.py)")
    ap.add_argument("--out", default="results/tmp", help="папка эксперимента для csv")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    d = load_dataset(args.data)
    meta = d["meta"]
    drugs = meta["top_drugs"]
    n_classes = meta["n_classes"]
    reg_mask, excluded = reg_mask_from_meta(meta, args.min_dose_cv)
    ref_idx = ref_idx_from_meta(meta)

    g_all = d["groups_train"]
    idx = subsample_idx(g_all, args.patients)
    ok = get_dose_ok(d, "train", idx)
    X, yc, yr = training_arrays(d, idx)
    groups = g_all[idx]
    print(f"Данные: {args.data} | {X.shape[0]} госпитализаций, {len(np.unique(groups))} пациентов, "
          f"{X.shape[1]} признаков, {n_classes} препаратов | XGBoost потоков: {args.jobs}")
    if args.params_json:
        print(f"XGBoost: подобранные параметры {args.params_json}: {json.load(open(args.params_json))}")
    print(f"XGBoost: depth={args.max_depth} lr={args.lr} до {args.n_estimators} деревьев, "
          f"early stopping {args.es_rounds} | inner val={args.val_frac}")
    print(f"R2 по препаратам по {int(reg_mask.sum())}/{n_classes}; исключены: {excluded}")

    raw_path = f"{args.out}/xgb_cv_raw.csv"
    done = load_done(raw_path, args.resume)
    progress = Progress(raw_path, len(args.seeds) * args.k_folds, done)

    if args.k_folds > 0:
        for seed in args.seeds:
            print(f"\n=== seed {seed} | xgboost_baseline ===")
            for fold_idx, (tr, va) in enumerate(make_group_folds(groups, args.k_folds, seed), start=1):
                if progress.skip("xgboost_baseline", seed, fold_idx):
                    print(f"  fold {fold_idx}: уже посчитан, пропускаю")
                    continue
                t0 = time.time()
                (Xf, ycf, yrf, okf), (Xv, ycv, yrv, okv) = split_xy(X[tr], yc[tr], yr[tr], ok[tr], groups[tr],
                                                                   args.val_frac, seed * 100 + fold_idx)
                P, D, R, thr = xgb_fit_predict(Xf, ycf, yrf, okf, Xv, ycv, yrv, okv, X[va], seed + fold_idx, args)
                m, _ = compute_metrics(P, D, R, yc[va], yr[va], reg_mask, thresholds=thr, dose_ok=ok[va],
                                       ref_idx=ref_idx)
                row = {"strategy": "xgboost_baseline", "seed": seed, "fold": fold_idx}
                row.update({f"val_{k}": v for k, v in m.items()})
                dt = time.time() - t0
                eta = progress.save(row, dt)
                print(f"  fold {fold_idx}: {fmt_metrics(m)} [{dt:.0f}s] | {eta}")

        # сводка: XGBoost + нейросети из train_nn.py (если есть)
        parts = [pd.read_csv(raw_path)]
        nn_path = f"{args.out}/cv_raw.csv"
        if os.path.exists(nn_path):
            parts.append(pd.read_csv(nn_path))
        df = pd.concat(parts, ignore_index=True)
        df = df[df["seed"].isin(args.seeds)]
        stats, pretty, note = summarize(df)
        stats.to_csv(f"{args.out}/all_cv_summary.csv")
        print(f"\n===== Кросс-валидация ({'нейросети + ' if len(parts) > 1 else ''}XGBoost): {note} =====")
        print(pretty.to_string())

    if not args.no_test:
        seed = args.seeds[0]
        X_te = d["X_test"].astype(np.float32)
        yc_te, yr_te = d["y_class_test"].astype(np.float32), d["y_reg_test"].astype(np.float32)
        print(f"\n===== Финальный тест XGBoost: {X_te.shape[0]} госпитализаций =====")
        ok_te = get_dose_ok(d, "test")
        (Xf, ycf, yrf, okf), (Xv, ycv, yrv, okv) = split_xy(X, yc, yr, ok, groups, args.val_frac, seed * 100)
        P, D, R, thr, regs = xgb_fit_predict(Xf, ycf, yrf, okf, Xv, ycv, yrv, okv, X_te, seed, args,
                                             return_models=True)
        m, pdr = compute_metrics(P, D, R, yc_te, yr_te, reg_mask, thresholds=thr, dose_ok=ok_te,
                                 ref_idx=ref_idx)
        if args.save_preds:
            np.savez_compressed(f"{args.out}/test_preds_xgb.npz", P=P, R=R,
                                thr=thr if thr is not None else np.full(n_classes, 0.5, np.float32))
        test_df = pd.DataFrame([{"model": "xgboost_baseline", **m}]).set_index("model")
        test_df.to_csv(f"{args.out}/xgb_test_metrics.csv")
        print(test_df.round(4).to_string())

        pos = ok_te == 1
        pd_df = pd.DataFrame({"xgboost_baseline": pdr}, index=drugs)
        pd_df["dose_cv_train"] = [meta["dose_info"][dr]["cv"] for dr in drugs]
        pd_df["in_r2_metric"] = reg_mask
        pd_df["threshold"] = thr if thr is not None else np.nan
        pd_df["true_mean_assigned"] = [yr_te[pos[:, k], k].mean() for k in range(n_classes)]
        pd_df["pred_mean_assigned"] = [R[pos[:, k], k].mean() for k in range(n_classes)]
        pd_df.to_csv(f"{args.out}/xgb_test_r2_per_drug.csv")
        print("\nR2 по препаратам на test (XGBoost):")
        print(pd_df.round(3).to_string())

        # какие признаки регрессор доз использует сильнее всего (полезно для статьи)
        names = np.array(meta["feature_names"])
        top = {dr: ", ".join(names[np.argsort(r.feature_importances_)[::-1][:6]]) for dr, r in zip(drugs, regs)
               if r is not None}
        pd.Series(top, name="top_features_dose").to_csv(f"{args.out}/xgb_top_features.csv")
        print("\nТоп признаков регрессора доз (по gain):")
        for dr in top:
            print(f"  {dr:32s} {top[dr]}")


if __name__ == "__main__":
    main()
