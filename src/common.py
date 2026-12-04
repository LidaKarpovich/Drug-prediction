"""
Общие функции для train_nn.py (нейросети) и train_xgb.py (XGBoost).

Модуль НЕ импортирует torch и xgboost, поэтому его можно безопасно использовать
в отдельном процессе для XGBoost: torch и xgboost в одном процессе на macOS
конфликтуют из-за двух разных копий OpenMP (зависание или segmentation fault).

Здесь лежит всё, что обязано совпадать у двух скриптов:
загрузка датасета, подвыборка пациентов, фолды GroupKFold, внутренний val,
подбор порогов, метрики, сохранение строк, сводка.

Новое в этой версии:
  - inner_split: внутренний валидационный кусок train-фолда (по пациентам) — для early stopping
    и подбора порогов. Одинаковый для нейросети и XGBoost, поэтому сравнение честное.
  - tune_thresholds: порог на препарат, максимизирующий F1 на внутреннем val.
  - метрики precision_t / recall_t / f1_t — на подобранных порогах (AUC от порогов не зависит).
  - r2_soft — глобальный R2 для «ожидаемой дозы» P * R. При MSE это оптимальный прогноз, когда
    назначение неизвестно; жёсткая маска (P > 0.5) обнуляет дозу у всех пропущенных назначений
    и потому сильно занижает глобальный R2. Старый r2 оставлен для сравнимости.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

METRICS = ["acc", "auc", "patient_auc", "precision", "recall", "f1", "precision_t", "recall_t", "f1_t",
           "r2", "r2_soft", "r2_drug_macro", "r2_drug_median"]
# 20 препаратов датасетов ds3/ds4: на датасетах с бо́льшим списком метрики считаются и по ним (суффикс _ref20),
# чтобы результаты были сравнимы с прошлыми прогонами
REF_DRUGS = ["acetaminophen", "heparin", "docusate sodium", "ondansetron", "oxycodone (immediate release)",
             "potassium chloride", "aspirin", "magnesium sulfate", "bisacodyl", "glucagon", "lorazepam",
             "hydromorphone (dilaudid)", "polyethylene glycol", "furosemide", "pantoprazole",
             "metoprolol tartrate", "glucose gel", "atorvastatin", "omeprazole", "vancomycin"]
REF_METRICS = ["auc", "patient_auc", "f1", "f1_t", "r2_drug_macro"]
METRICS = METRICS + [f"{m}_ref20" for m in REF_METRICS]
RAW_COLS = (["strategy", "seed", "fold"] + [f"val_{m}" for m in METRICS]
            + [f"train_{m}" for m in METRICS] + ["seconds"])
SUBSAMPLE_SEED = 12345
THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def line_buffered_output():
    """Чтобы при запуске через '| tee' строки появлялись сразу, а не блоками по 8 КБ."""
    try:
        sys.stdout.reconfigure(line_buffering=True)
        sys.stderr.reconfigure(line_buffering=True)
    except AttributeError:
        pass


# ============================================================
# ДАННЫЕ
# ============================================================
def load_dataset(path):
    """Возвращает dict numpy-массивов + meta. Поддерживает .npz (новый формат) и .pt (старый)."""
    if path.endswith(".npz"):
        z = np.load(path, allow_pickle=False)
        d = {k: z[k] for k in z.files if k != "meta_json"}
        d["meta"] = json.loads(str(z["meta_json"]))
        return d
    import torch  # только для старого формата .pt
    raw = torch.load(path, weights_only=False)
    d = {k: (v.numpy() if hasattr(v, "numpy") else v) for k, v in raw.items() if k != "meta"}
    d["meta"] = raw["meta"]
    return d


def get_dose_ok(d, split, idx=None, y_c=None):
    """Маска наблюдённых доз из датасета (v4+). В старых датасетах её нет -> маска = y_class."""
    key = f"dose_ok_{split}"
    if key in d:
        a = d[key].astype(np.float32)
    else:
        a = (d[f"y_class_{split}"] if y_c is None else y_c).astype(np.float32)
    return a if idx is None else a[idx]


def save_dataset(path, arrays, meta):
    np.savez_compressed(path, meta_json=np.array(json.dumps(meta)), **arrays)


def subsample_idx(groups, n_patients):
    """Одинаковая подвыборка пациентов для всех скриптов (фиксированный seed)."""
    uniq = np.unique(groups)
    if not n_patients or n_patients >= len(uniq):
        return np.arange(len(groups))
    rng = np.random.default_rng(SUBSAMPLE_SEED)
    keep = rng.choice(uniq, size=n_patients, replace=False)
    return np.where(np.isin(groups, keep))[0]


def reg_mask_from_meta(meta, min_cv):
    drugs = meta["top_drugs"]
    cvs = np.array([meta["dose_info"][d]["cv"] for d in drugs], dtype=float)
    mask = np.nan_to_num(cvs, nan=0.0) >= min_cv
    excluded = [d for d, k in zip(drugs, mask) if not k]
    return mask, excluded


def ref_idx_from_meta(meta):
    """Индексы REF_DRUGS в списке препаратов датасета; None, если список и так совпадает или неполон."""
    drugs = meta["top_drugs"]
    if drugs == REF_DRUGS or not set(REF_DRUGS) <= set(drugs):
        return None
    return np.array([drugs.index(d) for d in REF_DRUGS])


def make_group_folds(groups, k, seed):
    try:
        gkf = GroupKFold(n_splits=k, shuffle=True, random_state=seed)      # sklearn >= 1.6
    except TypeError:
        print("  (sklearn < 1.6: GroupKFold без shuffle — фолды одинаковы для всех seed)")
        gkf = GroupKFold(n_splits=k)
    return list(gkf.split(np.zeros(len(groups)), groups=groups))


def inner_split(groups, frac, seed):
    """Делит индексы 0..n-1 на (fit, val) по пациентам. frac <= 0 -> весь набор в fit, val пустой."""
    n = len(groups)
    if not frac or frac <= 0:
        return np.arange(n), np.array([], dtype=int)
    gss = GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    fit, val = next(gss.split(np.zeros(n), groups=groups))
    return np.sort(fit), np.sort(val)


# ============================================================
# ПОРОГИ
# ============================================================
def tune_thresholds(y, p, grid=THRESHOLD_GRID):
    """Порог на каждый препарат, максимизирующий F1 на (y, p). Возвращает массив длины K."""
    y = np.asarray(y, dtype=np.float32)
    p = np.asarray(p, dtype=np.float32)
    K = y.shape[1]
    best_f1 = np.full(K, -1.0)
    best_t = np.full(K, 0.5)
    pos = y.sum(0)
    for t in grid:
        pred = (p > t).astype(np.float32)
        tp = (pred * y).sum(0)
        fp = (pred * (1 - y)).sum(0)
        fn = pos - tp
        denom = 2 * tp + fp + fn
        f1 = np.divide(2 * tp, denom, out=np.zeros(K), where=denom > 0)
        better = f1 > best_f1
        best_f1[better] = f1[better]
        best_t[better] = t
    return best_t.astype(np.float32)


# ============================================================
# МЕТРИКИ (совпадают с вашими функциями для синтетики)
# ============================================================
def macro_auc(y, p):
    aucs = [roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1]) if 0 < y[:, k].sum() < len(y)]
    return float(np.mean(aucs)) if aucs else float("nan")


def patient_auc(y, p):
    """AUC внутри каждой строки (ранжирование препаратов у одного пациента), векторизовано."""
    n_pos = y.sum(1)
    n_neg = y.shape[1] - n_pos
    ok = (n_pos > 0) & (n_neg > 0)
    if not ok.any():
        return float("nan")
    r = rankdata(p[ok], axis=1)
    s = (r * y[ok]).sum(1)
    auc = (s - n_pos[ok] * (n_pos[ok] + 1) / 2) / (n_pos[ok] * n_neg[ok])
    return float(auc.mean())


def prf_macro(y, preds):
    tp = (preds * y).sum(0)
    fp = (preds * (1 - y)).sum(0)
    fn = ((1 - preds) * y).sum(0)
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return float(prec.mean()), float(rec.mean()), float(f1.mean())


def r2_global(y_r, doses):
    """R2 по всей матрице доз (как в статье): y_r уже обнулён у неназначенных."""
    ss_res = ((y_r - doses) ** 2).sum()
    ss_tot = ((y_r - y_r.mean()) ** 2).sum()
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")


def r2_per_drug(y_r, doses_raw, y_c, dose_ok=None):
    """R2 по каждому препарату на ИСТИННО назначенных, по немаскированной дозе.
    dose_ok (из датасета v4): только назначенные с НАБЛЮДЁННОЙ дозой (без импутации медианой)."""
    out = []
    for k in range(y_c.shape[1]):
        m = (y_c[:, k] == 1) if dose_ok is None else (np.asarray(dose_ok)[:, k] == 1)
        if m.sum() < 2:
            out.append(float("nan"))
            continue
        yt, yp = y_r[m, k], doses_raw[m, k]
        ss_tot = ((yt - yt.mean()) ** 2).sum()
        out.append(float("nan") if ss_tot == 0 else float(1 - ((yt - yp) ** 2).sum() / ss_tot))
    return out


def compute_metrics(probs, doses, doses_raw, y_c, y_r, reg_mask=None, thresholds=None, dose_ok=None,
                    ref_idx=None):
    """reg_mask: препараты, по которым считается R2 по препаратам (без почти постоянных доз).
    thresholds: порог на препарат (из tune_thresholds) -> precision_t / recall_t / f1_t; иначе NaN.
    ref_idx: индексы REF_DRUGS (ref_idx_from_meta) -> дополнительно метрики *_ref20 по этим препаратам."""
    y_c = np.asarray(y_c, dtype=np.float32)
    preds = (probs > 0.5).astype(np.float32)
    precision, recall, f1 = prf_macro(y_c, preds)
    if thresholds is not None:
        preds_t = (probs > np.asarray(thresholds)[None, :]).astype(np.float32)
        precision_t, recall_t, f1_t = prf_macro(y_c, preds_t)
    else:
        precision_t = recall_t = f1_t = float("nan")
    per_drug = r2_per_drug(y_r, doses_raw, y_c, dose_ok)
    sel = np.array(per_drug, dtype=float)
    if reg_mask is not None:
        sel = sel[np.asarray(reg_mask, dtype=bool)]
    sel = sel[~np.isnan(sel)]
    m = dict(
        acc=float((preds == y_c).mean()),
        auc=macro_auc(y_c, probs),
        patient_auc=patient_auc(y_c, probs),
        precision=precision, recall=recall, f1=f1,
        precision_t=precision_t, recall_t=recall_t, f1_t=f1_t,
        r2=r2_global(y_r, doses),
        r2_soft=r2_global(y_r, probs * doses_raw),
        r2_drug_macro=float(sel.mean()) if len(sel) else float("nan"),
        r2_drug_median=float(np.median(sel)) if len(sel) else float("nan"),
    )
    if ref_idx is not None:
        k = np.asarray(ref_idx)
        sub, _ = compute_metrics(
            probs[:, k], doses[:, k], doses_raw[:, k], y_c[:, k], np.asarray(y_r)[:, k],
            reg_mask=None if reg_mask is None else np.asarray(reg_mask)[k],
            thresholds=None if thresholds is None else np.asarray(thresholds)[k],
            dose_ok=None if dose_ok is None else np.asarray(dose_ok)[:, k])
        m.update({f"{name}_ref20": sub[name] for name in REF_METRICS})
    return m, per_drug


def fmt_metrics(m):
    """Короткая строка для логов фолда."""
    return (f"auc={m['auc']:.3f} f1={m['f1']:.3f} f1_t={m['f1_t']:.3f} "
            f"r2={m['r2']:.3f} r2_soft={m['r2_soft']:.3f} r2_drug={m['r2_drug_macro']:.3f}")


# ============================================================
# СОХРАНЕНИЕ И СВОДКА
# ============================================================
class Progress:
    """Сохраняет каждую готовую строку в CSV сразу и печатает оценку оставшегося времени."""

    def __init__(self, raw_path, total, done):
        self.raw_path, self.total, self.done = raw_path, total, done
        self.n_done = len(done)
        self.times = []

    def skip(self, strategy, seed, fold):
        return (strategy, int(seed), int(fold)) in self.done

    def save(self, row, seconds):
        row = dict(row, seconds=seconds)
        header = not os.path.exists(self.raw_path)
        cols = RAW_COLS
        if not header:   # дописываем в существующий файл в ЕГО порядке колонок (старые файлы без новых метрик)
            cols = list(pd.read_csv(self.raw_path, nrows=0).columns)
        pd.DataFrame([row]).reindex(columns=cols).to_csv(
            self.raw_path, mode="a", header=header, index=False)
        self.n_done += 1
        self.times.append(seconds)
        left = self.total - self.n_done
        eta_h = left * float(np.mean(self.times)) / 3600
        return f"готово {self.n_done}/{self.total}, осталось ~{eta_h:.1f} ч"


def load_done(raw_path, resume):
    """Готовые фолды из CSV. Без --resume старый файл переименовывается, а не затирается."""
    import time
    if not os.path.exists(raw_path):
        return set()
    if resume:
        old = pd.read_csv(raw_path)
        done = set(zip(old["strategy"], old["seed"].astype(int), old["fold"].astype(int)))
        print(f"--resume: в {raw_path} уже {len(done)} готовых фолдов, они будут пропущены")
        return done
    bak = raw_path.replace(".csv", f"_old_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    os.rename(raw_path, bak)
    print(f"Старый {raw_path} переименован в {bak} (для продолжения используйте --resume)")
    return set()


def summarize(df):
    cols = [f"val_{m}" for m in METRICS if f"val_{m}" in df.columns and df[f"val_{m}"].notna().any()]
    per_seed = df.groupby(["strategy", "seed"])[cols].mean().reset_index()
    if per_seed["seed"].nunique() > 1:
        stats = per_seed.groupby("strategy")[cols].agg(["mean", "std"])
        note = "mean ± std по seed (каждый seed = среднее по фолдам)"
    else:
        stats = df.groupby("strategy")[cols].agg(["mean", "std"])
        note = "mean ± std по фолдам (один seed)"
    pretty = pd.DataFrame(index=stats.index)
    for c in cols:
        pretty[c.replace("val_", "")] = [f"{m:.4f} ± {s:.4f}" for m, s in
                                         zip(stats[(c, "mean")], stats[(c, "std")].fillna(0))]
    return stats, pretty, note
