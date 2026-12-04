"""Метрики задачи «уровень дозы» (общие для сети и XGBoost)."""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def level_metrics(lv, pred, in_metric, n_classes, min_obs=30):
    """lv: истинный класс уровня (N, K), -1 = вне задачи; pred: предсказанный класс (N, K).
    По препарату (на парах с lv >= 0): точность, macro-F1 по классам, точность правила «всегда самая частая
    доза» (класс 0). Сводка — среднее по препаратам из in_metric с >= min_obs наблюдений в test."""
    rows = []
    for k in range(lv.shape[1]):
        m = lv[:, k] >= 0
        n = int(m.sum())
        if n < min_obs:
            rows.append(dict(n_test=n, level_acc=np.nan, level_f1=np.nan, mode_acc=np.nan, mode_f1=np.nan))
            continue
        t, p = lv[m, k], pred[m, k]
        labels = np.unique(t)
        rows.append(dict(n_test=n, level_acc=float((t == p).mean()),
                         level_f1=float(f1_score(t, p, labels=labels, average="macro", zero_division=0)),
                         mode_acc=float((t == 0).mean()),
                         mode_f1=float(f1_score(t, np.zeros_like(t), labels=labels, average="macro", zero_division=0))))
    per = pd.DataFrame(rows)
    per["in_metric"] = in_metric
    sel = per[per["in_metric"] & per["level_acc"].notna()]
    summary = dict(level_acc=float(sel["level_acc"].mean()), level_f1=float(sel["level_f1"].mean()),
                   mode_acc=float(sel["mode_acc"].mean()), mode_f1=float(sel["mode_f1"].mean()),
                   level_drugs=int(len(sel)),
                   level_better_than_mode=int((sel["level_acc"] > sel["mode_acc"]).sum()))
    return summary, per
