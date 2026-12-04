"""
DrugMoE на MIMIC-IV: 9 стратегий обучения, GroupKFold по пациентам, финальный тест.

XGBoost baseline вынесен в отдельный train_xgb.py: torch и xgboost в одном процессе
на macOS конфликтуют (две копии OpenMP) -> зависание или segmentation fault.

Нужны: common.py рядом и датасет от build_dataset.py в data/ (старые датасеты тоже читаются).
Запускать из корня проекта.

Что изменилось по сравнению с прошлой версией
  1. *_frozen стратегии: раньше во второй фазе замораживалась только голова, а общий энкодер
     переобучался под другую задачу, и замороженная голова получала «чужие» признаки
     (отсюда AUC 0.58–0.60 у class_then_reg_frozen и R2 -0.9 у reg_then_class_frozen).
     Старые варианты оставлены как есть (их результат — честная находка для статьи),
     добавлены *_frozen_trunk: во второй фазе заморожены энкодер + MoE + первая голова,
     учится только вторая голова; замороженные блоки переводятся в eval (BatchNorm не плывёт).
  2. --arch wide: энкодер 512-256-128 (ReLU), BCE с логитами, AdamW + косинусный lr —
     лучшая конфигурация из diag_nn.py. --arch base = прежняя сеть один в один.
  3. Внутренний val (--val-frac, по пациентам, тот же, что в train_xgb.py): early stopping
     с восстановлением лучших весов в каждой фазе (--patience) и подбор порога на препарат.
     Метрики f1_t / recall_t / precision_t — на этих порогах, r2_soft — R2 для P * доза.

  4. (v4) --moe mmoe: свой гейт у задачи назначения и у задачи дозы (Multi-gate MoE);
     --dose-skip: голова дозы получает и исходные признаки (прошлая доза, вес), а не только латент.
     Если в датасете есть dose_ok (build_dataset.py v4), потеря и R2 дозы считаются только по наблюдённым дозам.

Примеры:
    # рекомендуемый прогон на датасете v4 (постановка admission24)
    python src/train_nn.py --data data/ds4_adm24.npz --strategies all --seeds 42 43 44 --patients 0 \\
        --normalize-doses --arch wide --moe mmoe --dose-skip --num-experts 8 --batch-size 1024 --out results/ds4adm_full_mmoe
    # тот же прогон с ClassicMoE — сравнение для статьи (что даёт MMoE)
    python src/train_nn.py --data data/ds4_adm24.npz --strategies all --seeds 42 43 44 --patients 0 \\
        --normalize-doses --arch wide --batch-size 1024 --out results/ds4adm_full
    # быстро проверить на 20k пациентах одну стратегию
    python src/train_nn.py --strategies joint_curriculum --patients 20000 --normalize-doses --arch wide --out results/ds4adm_20k
    # точное воспроизведение старых результатов
    python src/train_nn.py --data archive/old_data/ds2.npz --strategies all --seeds 42 43 44 --arch base --val-frac 0 --out results/ds2_repro

Результаты в папке --out: cv_raw.csv (каждый фолд дописывается сразу), cv_summary.csv,
            test_metrics.csv, test_r2_per_drug.csv (+ подобранные пороги)
"""

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
import torch.nn.functional as F
import torch.optim as optim

from common import (Progress, compute_metrics, fmt_metrics, get_dose_ok, inner_split, line_buffered_output,
                          load_dataset, load_done, make_group_folds, ref_idx_from_meta, reg_mask_from_meta, subsample_idx,
                          summarize, tune_thresholds)

line_buffered_output()
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)


# ============================================================
# МОДЕЛЬ (как в статье: MLP-энкодер -> ClassicMoE -> две головы, STE-маска)
# ============================================================
class Expert(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, dim))

    def forward(self, x):
        return self.net(x)


class MLPBlock(nn.Module):
    """act='relu_tanh': первый слой ReLU, остальные Tanh (как в статье); act='relu': везде ReLU."""

    def __init__(self, layer_sizes, dropout=0.3, use_batchnorm=True, act="relu_tanh"):
        super().__init__()
        self.layers = nn.ModuleList()
        self.use_batchnorm = use_batchnorm
        self.dropout = dropout
        n = len(layer_sizes) - 1
        if act == "relu_tanh":
            self.activations = nn.ModuleList([nn.ReLU()] + [nn.Tanh() for _ in range(n - 1)])
        else:
            self.activations = nn.ModuleList([nn.ReLU() for _ in range(n)])
        for i in range(n):
            layer = nn.Linear(layer_sizes[i], layer_sizes[i + 1])
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
            self.layers.append(layer)
        self.bns = nn.ModuleList([nn.BatchNorm1d(s) for s in layer_sizes[1:]]) if use_batchnorm else None

    def forward(self, x):
        out = x
        for i, layer in enumerate(self.layers):
            out = layer(out)
            if self.use_batchnorm:
                out = self.bns[i](out)
            out = self.activations[i](out)
            if self.dropout > 0:
                out = F.dropout(out, p=self.dropout, training=self.training)
        return out


class TabularResidualEncoder(nn.Module):
    """Tabular residual MLP baseline; keeps the task heads/history while replacing the MoE backbone.

    Architecture family: Gorishniy et al., Revisiting Deep Learning Models for Tabular Data (2021).
    This is a local adaptation for the two-task medication model, not a reproduction of tuned paper results.
    """

    def __init__(self, input_dim, latent, width=512, depth=3, dropout=0.2):
        super().__init__()
        self.input = nn.Linear(input_dim, width)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.BatchNorm1d(width), nn.Linear(width, 2 * width), nn.ReLU(),
                          nn.Dropout(dropout), nn.Linear(2 * width, width), nn.Dropout(dropout))
            for _ in range(depth)])
        self.output = nn.Sequential(nn.BatchNorm1d(width), nn.ReLU(), nn.Linear(width, latent))

    def forward(self, x):
        h = self.input(x)
        for block in self.blocks:
            h = h + block(h)
        return self.output(h)


class NoExperts(nn.Module):
    """Preserve the forward interface for the residual baseline without introducing any experts."""

    def forward(self, x):
        return x, x.new_ones((len(x), 1))


class Gate(nn.Module):
    def __init__(self, dim, num_experts):
        super().__init__()
        self.linear = nn.Linear(dim, num_experts)

    def forward(self, x):
        return F.softmax(self.linear(x), dim=-1)


class ClassicMoE(nn.Module):
    def __init__(self, dim, hidden_dim, num_experts):
        super().__init__()
        self.experts = nn.ModuleList([Expert(dim, hidden_dim) for _ in range(num_experts)])
        self.gate = Gate(dim, num_experts)

    def forward(self, x):
        g = self.gate(x)
        outs = torch.stack([e(x) for e in self.experts], dim=1)
        return torch.sum(g.unsqueeze(-1) * outs, dim=1), g


class MMoE(nn.Module):
    """Multi-gate MoE (Ma et al., KDD 2018): общие эксперты, у КАЖДОЙ задачи свой гейт.
    Задачи здесь две: назначение и доза. Возвращает (z_class, z_reg), гейты."""

    def __init__(self, dim, hidden_dim, num_experts, n_tasks=2):
        super().__init__()
        self.experts = nn.ModuleList([Expert(dim, hidden_dim) for _ in range(num_experts)])
        self.gates = nn.ModuleList([Gate(dim, num_experts) for _ in range(n_tasks)])

    def forward(self, x):
        outs = torch.stack([e(x) for e in self.experts], dim=1)          # B x E x D
        gs = [g(x) for g in self.gates]
        zs = [torch.sum(g.unsqueeze(-1) * outs, dim=1) for g in gs]
        return zs, torch.stack(gs, dim=1)                                 # гейты: B x T x E


class PerDrugMLP(nn.Module):
    """Отдельная маленькая MLP-голова дозы на каждый препарат (векторизовано)."""

    def __init__(self, dim, K, h=32):
        super().__init__()
        self.K, self.h = K, h
        self.fc1 = nn.Linear(dim, K * h)
        self.w2 = nn.Parameter(torch.randn(K, h) * (1.0 / math.sqrt(h)))
        self.b2 = nn.Parameter(torch.zeros(K))

    def forward(self, z):
        hid = F.relu(self.fc1(z)).view(-1, self.K, self.h)
        return torch.einsum("bkh,kh->bk", hid, self.w2) + self.b2


CLASS_LOCAL_PREFIXES = ("prior_rx", "prior_dose", "pre_rx", "home", "ed_given", "note_rx", "note_dose",
                        "hist_n", "hist_recency", "hist_meandose")


class OwnDrugClassifier(nn.Module):
    """Small drug-specific nonlinear correction, conditioned on the shared patient representation."""

    def __init__(self, idx, latent, width, dropout):
        super().__init__()
        idx = torch.as_tensor(idx, dtype=torch.long)
        self.register_buffer("idx", idx.clamp(min=0))
        self.register_buffer("mask", (idx >= 0).float())
        K, m = idx.shape
        self.w1 = nn.Parameter(torch.randn(K, m, width) / math.sqrt(m))
        self.b1 = nn.Parameter(torch.zeros(K, width))
        self.context = nn.Linear(latent, width, bias=False)
        self.w2 = nn.Parameter(torch.zeros(K, width))
        self.dropout = dropout

    def forward(self, x, z):
        own = x[:, self.idx] * self.mask
        h = torch.einsum("bkm,kmh->bkh", own, self.w1) + self.b1 + self.context(z).unsqueeze(1)
        h = F.dropout(F.relu(h), p=self.dropout, training=self.training)
        return (h * self.w2).sum(-1)


# общие клинические признаки для --dose-covariates: от них зависят дозы, рассчитываемые по весу или по функции
# почек (vancomycin, enoxaparin, famotidine), и электролиты (potassium chloride, magnesium sulfate)
DOSE_COVARIATES = ["age_at_admit", "gender_F", "omr_weight_kg", "omr_weight_kg__missing", "omr_bmi",
                   "lab_creatinine", "lab_creatinine__missing", "lab_bun", "omr_egfr", "omr_egfr__missing",
                   "lab_albumin", "lab_potassium", "lab_magnesium", "lab_inr", "lab_platelets"]


class DosePrior(nn.Module):
    """Поправка дозы на собственные признаки препарата (prior_rx_X, prior_dose_X): по весу на признак.
    Хронические препараты обычно назначают в прошлой дозе; так сеть получает этот сигнал напрямую,
    без доступа ко всем признакам (как --dose-skip), на котором голова дозы переобучается."""

    def __init__(self, idx):
        super().__init__()
        idx = torch.as_tensor(idx, dtype=torch.long)          # (K, m); -1 = такого признака нет
        self.register_buffer("idx", idx.clamp(min=0))
        self.register_buffer("mask", (idx >= 0).float())
        self.w = nn.Parameter(torch.zeros(idx.shape))

    def forward(self, x):
        return (x[:, self.idx] * self.w * self.mask).sum(-1)


class DosePriorValues(nn.Module):
    """--dose-prior-onehot: «доза как в прошлый раз» по точным значениям. Признак прошлой дозы препарата
    сравнивается с M его частыми значениями на train (одно из них — «раньше не назначался»); у каждого значения
    (и у «другого») своя добавка к z-оценке дозы. Линейная поправка DosePrior так не умеет: прошлая доза
    хранится как log1p(доза), а цель — z-оценка дозы в исходной шкале."""

    def __init__(self, idx, vals, idx2=None, vals2=None):
        """idx2/vals2 (--note-prior): второй ключ — доза в списке выписки последнего эпикриза; тогда добавка своя
        у каждой ПАРЫ (значение прошлой дозы, значение дозы при выписке)."""
        super().__init__()
        self.pair = idx2 is not None
        keys = [("", idx, vals)] + ([("2", idx2, vals2)] if self.pair else [])
        sizes = []
        for sfx, ix, vl in keys:
            ix = torch.as_tensor(ix, dtype=torch.long)                    # (K,), -1 = признака нет
            self.register_buffer("idx" + sfx, ix.clamp(min=0))
            self.register_buffer("has" + sfx, (ix >= 0).long())
            self.register_buffer("vals" + sfx, torch.as_tensor(vl, dtype=torch.float32))   # (K, M), пусто = 1e9
            sizes.append(vl.shape[1] + 1)
        self.M2 = sizes[1] if self.pair else 1
        self.w = nn.Parameter(torch.zeros(self.vals.shape[0], sizes[0] * self.M2))

    def _index(self, x, sfx):
        xd = x[:, getattr(self, "idx" + sfx)]
        vals = getattr(self, "vals" + sfx)
        hit = (xd.unsqueeze(-1) - vals).abs() < 1e-4
        i = torch.where(hit.any(-1), hit.float().argmax(-1), torch.full_like(xd, vals.shape[1], dtype=torch.long))
        return i * getattr(self, "has" + sfx)                              # нет признака -> 0

    def combo(self, x):
        """(B, K) номер ячейки (значение или пара значений) — для каждого препарата."""
        c = self._index(x, "")
        if self.pair:
            c = c * self.M2 + self._index(x, "2")
        return c

    def forward(self, x):
        c = self.combo(x)
        has = self.has.float() if not self.pair else ((self.has + self.has2) > 0).float()
        return self.w[torch.arange(c.shape[1], device=x.device).unsqueeze(0), c] * has


def prior_dose_values(X, idx, M):
    """По препарату: M самых частых значений признака прошлой дозы (по обучающим данным)."""
    vals = np.full((len(idx), M), 1e9, np.float32)
    for k, j in enumerate(idx):
        if j < 0:
            continue
        u, c = np.unique(X[:, j], return_counts=True)
        top = u[np.argsort(-c)[:M]]
        vals[k, :len(top)] = top
    return vals


class HistoryEncoder(nn.Module):
    """--history: последовательность до L прошлых госпитализаций пациента (датасет с --export-history).
    Таблица госпитализаций хранится в модели (буферы); во входе x после основных признаков идут L индексов строк
    таблицы (-1 = нет) и L давностей (log1p дней). Два пути:
      * по препарату: для каждого препарата k и прошлой госпитализации l — [был ли, z-доза, давность, есть ли]
        + эмбеддинг препарата -> общая MLP -> пулинг по l (среднее, максимум, самая свежая) -> добавки к логиту
        назначения и к z-дозе препарата k (старт с нуля);
      * общий: вектор госпитализации (препараты, дозы, диагнозы, длительность, давность) -> внимание с запросом
        от текущего пациента (выход энкодера) -> добавка к представлению перед MoE (старт с нуля).
    Деревьям такую историю приходится сворачивать в ручные сводки (--hist-agg)."""

    def __init__(self, n_main, L, rx, dose_z, adm, latent, d_drug=16, h_drug=16, d_adm=128, n_out=2, notes=None):
        super().__init__()
        self.n_main, self.L = n_main, L
        # notes (датасет с --notes-hist): список выписки каждой прошлой госпитализации — был ли препарат, z-доза
        # (в той же шкале, что доза в стационаре), распознана ли доза, есть ли эпикриз
        self.use_notes = notes is not None
        self.note_availability_in_x = bool(notes.get("availability_in_x", False)) if self.use_notes else False
        if self.use_notes:
            self.register_buffer("n_rx", torch.as_tensor(notes["rx"], dtype=torch.uint8))
            self.register_buffer("n_dose", torch.as_tensor(notes["dose_z"], dtype=torch.float16))
            self.register_buffer("n_known", torch.as_tensor(notes["known"], dtype=torch.uint8))
            self.register_buffer("n_has", torch.as_tensor(notes["has"], dtype=torch.uint8))
        n_in = 8 if self.use_notes else 4
        self.register_buffer("rx", torch.as_tensor(rx, dtype=torch.uint8))            # (n_all, K)
        self.register_buffer("dose", torch.as_tensor(dose_z, dtype=torch.float16))   # (n_all, K)
        self.register_buffer("adm", torch.as_tensor(adm, dtype=torch.float16))       # (n_all, F)
        K = rx.shape[1]
        self.drug_emb = nn.Parameter(torch.randn(K, d_drug) * 0.1)
        self.drug_mlp = nn.Sequential(nn.Linear(n_in + d_drug, h_drug), nn.ReLU(), nn.Linear(h_drug, h_drug), nn.ReLU())
        self.drug_out = nn.Linear(3 * h_drug, n_out)    # 2: логит + z-доза; 1 + C: логит + C уровней дозы
        nn.init.zeros_(self.drug_out.weight)
        nn.init.zeros_(self.drug_out.bias)
        self.adm_in = nn.Sequential(nn.Linear(2 * K + adm.shape[1] + 1 + (2 * K + 1 if self.use_notes else 0), d_adm),
                                    nn.ReLU())
        self.query = nn.Linear(latent, d_adm)
        self.adm_out = nn.Linear(d_adm, latent)
        nn.init.zeros_(self.adm_out.weight)
        nn.init.zeros_(self.adm_out.bias)

    def forward(self, x, z):
        hidx = x[:, self.n_main:self.n_main + self.L].round().long()
        gap = x[:, self.n_main + self.L:self.n_main + 2 * self.L] / 5.0
        valid = hidx >= 0                                                # (B, L)
        B, L = hidx.shape
        K = self.rx.shape[1]
        hv = hidx[valid]                                                 # только существующие госпитализации
        gv = gap[valid].unsqueeze(-1)                                    # (Nv, 1)
        rx = self.rx[hv].float()                                         # (Nv, K)
        dose = self.dose[hv].float() * rx
        # путь по препарату
        chans = [rx, dose, gv.expand(-1, K), torch.ones_like(rx)]
        extra_adm = []
        if self.use_notes:
            nrx = self.n_rx[hv].float()
            nd = self.n_dose[hv].float()
            nk = self.n_known[hv].float()
            nh = self.n_has[hv].float().unsqueeze(-1)
            if self.note_availability_in_x:
                available = x[:, self.n_main + 2 * L:self.n_main + 3 * L][valid].unsqueeze(-1)
                nrx, nd, nk, nh = (value * available for value in (nrx, nd, nk, nh))
            chans += [nrx, nd, nk, nh.expand(-1, K)]
            extra_adm = [nrx, nd, nh]
        inp = torch.stack(chans, -1)                                     # (Nv, K, 4 или 8)
        e_v = self.drug_mlp(torch.cat([inp, self.drug_emb.unsqueeze(0).expand(len(hv), -1, -1)], -1))
        e = e_v.new_zeros(B, L, K, e_v.shape[-1])
        e[valid] = e_v
        m = valid.float().view(B, L, 1, 1)
        has = (valid.sum(1) > 0).float().view(B, 1, 1)
        mean = e.sum(1) / valid.sum(1).clamp(min=1).view(B, 1, 1).float()
        mx = (e - (1 - m) * 1e4).max(1).values * has
        pooled = torch.cat([mean, mx, e[:, 0]], -1)                      # (B, K, 3h); e[:, 0] = самая свежая
        off = self.drug_out(pooled)
        # общий путь: внимание по прошлым госпитализациям с запросом от текущего пациента
        a_v = self.adm_in(torch.cat([rx, dose] + extra_adm + [self.adm[hv].float(), gv], -1))       # (Nv, d)
        a = a_v.new_zeros(B, L, a_v.shape[-1])
        a[valid] = a_v
        q = self.query(z).unsqueeze(1)
        sc = (a * q).sum(-1) / math.sqrt(a.shape[-1]) - (~valid).float() * 1e4
        w = torch.softmax(sc, -1) * has.view(B, 1)
        ctx = self.adm_out((w.unsqueeze(-1) * a).sum(1))
        return ctx, off[..., 0], (off[..., 1] if off.shape[-1] == 2 else off[..., 1:])


def history_buffers(d, L):
    """Из датасета с --export-history: z-доза по препарату (статистики по госпитализациям train), признаки
    госпитализации (диагнозы, длительность) и столбцы для входа (индексы прошлых госпитализаций, давность)."""
    rx, dose = d["hist_rx"], d["hist_dose"].astype(np.float32)
    tr_rows = np.isin(d["hadm_all"], d["hadm_train"])
    mu = np.zeros(rx.shape[1], np.float32)
    sd = np.ones(rx.shape[1], np.float32)
    for k in range(rx.shape[1]):
        v = dose[tr_rows & (rx[:, k] == 1), k]
        v = v[v > 0]
        if len(v) > 1:
            mu[k], sd[k] = v.mean(), v.std() + 1e-3
    dose_z = np.where(rx == 1, (dose - mu) / sd, 0).astype(np.float16)
    adm = np.hstack([d["hist_dx"].astype(np.float32), d["hist_los"][:, None]]).astype(np.float16)
    cols = {split: np.hstack([d[f"hist_idx_{split}"][:, :L].astype(np.float32),
                              np.log1p(np.clip(d[f"hist_gap_{split}"][:, :L], 0, None)).astype(np.float32)])
            for split in ("train", "test")}
    notes = None
    if "hist_note_rx" in d:
        nrx, nd = d["hist_note_rx"], d["hist_note_dose"].astype(np.float32)
        known = (nrx == 1) & (nd > 0)
        notes = dict(rx=nrx, dose_z=np.where(known, (nd - mu) / sd, 0).astype(np.float16),
                     known=known.astype(np.uint8), has=d["hist_note_has"])
        if "hist_note_available_train" in d:
            for split in ("train", "test"):
                cols[split] = np.hstack([cols[split], d[f"hist_note_available_{split}"][:, :L].astype(np.float32)])
            notes["availability_in_x"] = True
    return rx, dose_z, adm, cols, notes


class ClassifierRegressorClassicMoE(nn.Module):
    def __init__(self, input_dim, hidden_dims=(256, 32), num_classes=20, num_experts=4,
                 dropout=0.3, lambda_reg=0.5, gamma=0.5, linear_dose=False,
                 act="relu_tanh", use_logits=False, dose_head="linear", moe="classic", dose_skip=False,
                 dose_prior_idx=None, class_skip=False, dose_wide=False, dose_prior_vals=None, history=None,
                 class_local_idx=None, class_local_width=16, class_balance_power=0.0,
                 backbone="moe", residual_width=512, residual_depth=3):
        super().__init__()
        self.lambda_reg = lambda_reg
        self.gamma = gamma
        self.linear_dose = linear_dose      # True при --normalize-doses: регрессор предсказывает z-оценку
        self.use_logits = use_logits        # True: BCE с логитами (численно стабильнее)
        self.moe_kind = moe                 # classic: один гейт на обе задачи; mmoe: свой гейт у каждой
        self.dose_skip = dose_skip          # True: голова дозы видит и латент, и исходные признаки (wide & deep)
        latent = hidden_dims[-1]
        if backbone == "resnet":
            if moe != "classic":
                raise ValueError("The residual baseline has no MoE gates")
            self.feature_extractor = TabularResidualEncoder(input_dim, latent, residual_width,
                                                            residual_depth, dropout)
            self.moe = NoExperts()
        elif backbone == "moe":
            self.feature_extractor = MLPBlock([input_dim] + list(hidden_dims), dropout=dropout, act=act)
            self.moe = MMoE(latent, latent * 2, num_experts) if moe == "mmoe" else ClassicMoE(latent, latent * 2, num_experts)
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        self.classifier = nn.Linear(latent, num_classes)     # sigmoid применяется в forward
        reg_in = latent + (input_dim if dose_skip else 0)
        self.regressor = PerDrugMLP(reg_in, num_classes) if dose_head == "mlp" else nn.Linear(reg_in, num_classes)
        self.dose_prior = DosePrior(dose_prior_idx) if dose_prior_idx is not None else None
        self.dose_prior_val = DosePriorValues(*dose_prior_vals) if dose_prior_vals is not None else None
        self.history = HistoryEncoder(latent=hidden_dims[-1], **history) if history is not None else None
        self.class_local = (OwnDrugClassifier(class_local_idx, latent, class_local_width, dropout)
                            if class_local_idx is not None else None)
        self.class_balance_power = class_balance_power
        self.register_buffer("class_pos_weight", torch.ones(num_classes))
        self.register_buffer("class_loss_scale", torch.ones(num_classes))
        # wide & deep для назначения: линейный путь признаки -> логиты в обход энкодера (старт с нуля).
        # Нужен, когда препаратов много: связи «своя история препарата -> препарат» не проходят через узкий латент.
        self.class_skip = nn.Linear(input_dim, num_classes, bias=False) if class_skip else None
        if self.class_skip is not None:
            nn.init.zeros_(self.class_skip.weight)
        # то же для дозы; в отличие от --dose-skip стартует с нуля и не смешивается с латентом в одной матрице
        self.dose_wide = nn.Linear(input_dim, num_classes, bias=False) if dose_wide else None
        if self.dose_wide is not None:
            nn.init.zeros_(self.dose_wide.weight)

    @torch.no_grad()
    def init_class_balance(self, y_fit):
        """Use fitting patients only; normalise the expected loss weight separately for each drug."""
        if self.class_balance_power <= 0:
            return
        p = y_fit.float().mean(0).to(self.class_pos_weight.device)
        count = float(len(y_fit))
        ratio = ((1 - p) * count).clamp(min=1) / (p * count).clamp(min=1)
        weight = ratio.pow(self.class_balance_power).clamp(min=1, max=50)
        self.class_pos_weight.copy_(weight)
        self.class_loss_scale.copy_(1 - p + weight * p)

    def forward(self, x, y_class=None, y_reg=None, y_mask=None):
        """y_mask: на каких (объект, препарат) считать потерю дозы — назначен И доза наблюдалась.
        По умолчанию = y_class (как раньше)."""
        xm = x if self.history is None else x[:, :self.history.n_main]
        z = self.feature_extractor(xm)
        if self.history is not None:
            ctx, off_c, off_d = self.history(x, z)
            z = z + ctx
        if self.moe_kind == "mmoe":
            (z_cls, z_reg), gates = self.moe(z)
        else:
            z_cls, gates = self.moe(z)
            z_reg = z_cls
        logits = self.classifier(z_cls)
        if self.class_skip is not None:
            logits = logits + self.class_skip(xm)
        if self.history is not None:
            logits = logits + off_c
        if self.class_local is not None:
            logits = logits + self.class_local(xm, z_cls)
        # Correct the known prior shift from positive-class weighting before reporting probabilities.
        probs = torch.sigmoid(logits - self.class_pos_weight.log())
        doses_raw = self.regressor(torch.cat([z_reg, xm], dim=1) if self.dose_skip else z_reg)
        if self.history is not None:
            doses_raw = doses_raw + off_d
        if self.dose_prior is not None:
            doses_raw = doses_raw + self.dose_prior(x)
        if self.dose_prior_val is not None:
            doses_raw = doses_raw + self.dose_prior_val(x)
        if self.dose_wide is not None:
            doses_raw = doses_raw + self.dose_wide(xm)
        if not self.linear_dose:
            doses_raw = F.softplus(doses_raw)
        decision_hard = (probs > 0.5).float()
        doses = doses_raw * (decision_hard + probs - probs.detach())     # straight-through маска
        out = {"probs": probs, "doses": doses, "doses_raw": doses_raw, "gates": gates}

        if y_class is not None and y_reg is not None:
            if self.use_logits:
                if self.class_balance_power > 0:
                    elementwise = F.binary_cross_entropy_with_logits(
                        logits, y_class, pos_weight=self.class_pos_weight, reduction="none")
                    loss_class = (elementwise / self.class_loss_scale).mean()
                else:
                    loss_class = F.binary_cross_entropy_with_logits(logits, y_class)
            else:
                loss_class = F.binary_cross_entropy(probs, y_class)
            mask_pos = y_class if y_mask is None else y_mask
            mask_neg = 1 - y_class
            loss_reg_pos = (mask_pos * (doses_raw - y_reg) ** 2).sum() / (mask_pos.sum() + 1e-8)
            loss_reg_neg = (mask_neg * doses_raw ** 2).sum() / (mask_neg.sum() + 1e-8)
            loss_reg = loss_reg_pos + self.gamma * loss_reg_neg
            out.update(loss=loss_class + self.lambda_reg * loss_reg,
                       loss_class=loss_class, loss_reg=loss_reg)
        return out


ARCH_PRESETS = {
    # прежняя сеть из статьи
    "base": dict(hidden=(256, 32), act="relu_tanh", dropout=0.2, use_logits=False, dose_head="linear",
                 lr=5e-4, weight_decay=1e-4, opt="adam", sched="none"),
    # лучшая по diag_nn.py: +0.02 AUC, F1 0.56 против 0.47 у base на том же фолде
    "wide": dict(hidden=(512, 256, 128), act="relu", dropout=0.1, use_logits=True, dose_head="linear",
                 lr=1e-3, weight_decay=1e-5, opt="adamw", sched="cosine"),
}


# ============================================================
# ОБУЧЕНИЕ
# ============================================================
STRATEGIES = {
    "class_then_reg_frozen": [
        {"loss": "class", "freeze": None, "epochs": 30},
        {"loss": "reg", "freeze": ["classifier"], "epochs": 30},
    ],
    "class_then_reg_frozen_trunk": [
        {"loss": "class", "freeze": None, "epochs": 30},
        {"loss": "reg", "freeze": ["trunk", "classifier"], "epochs": 30},
    ],
    "class_then_reg_finetune": [
        {"loss": "class", "freeze": None, "epochs": 30},
        {"loss": "both", "freeze": None, "epochs": 30},
    ],
    "reg_then_class_frozen": [
        {"loss": "reg", "freeze": None, "epochs": 30},
        {"loss": "class", "freeze": ["regressor"], "epochs": 30},
    ],
    "reg_then_class_frozen_trunk": [
        {"loss": "reg", "freeze": None, "epochs": 30},
        {"loss": "class", "freeze": ["trunk", "regressor"], "epochs": 30},
    ],
    "reg_then_class_finetune": [
        {"loss": "reg", "freeze": None, "epochs": 30},
        {"loss": "both", "freeze": None, "epochs": 30},
    ],
    "joint": [
        {"loss": "both", "freeze": None, "epochs": 60},
    ],
    "alternating": [
        *([{"loss": "class", "freeze": None, "epochs": 5},
           {"loss": "reg", "freeze": None, "epochs": 5}] * 6)
    ],
    "joint_curriculum": [
        {"loss": "both", "freeze": None, "epochs": 60, "lambda_schedule": (0.0, 0.5)},
    ],
}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def frozen_modules(model, names):
    table = {"classifier": [model.classifier] + ([model.class_skip] if model.class_skip is not None else [])
             + ([model.class_local] if model.class_local is not None else []),
             "regressor": [model.regressor] + [m for m in (model.dose_prior, model.dose_prior_val, model.dose_wide)
                                                if m is not None],
             "trunk": [model.feature_extractor, model.moe] + ([model.history] if model.history is not None else [])}
    mods = []
    for n in (names or []):
        if n not in table:
            raise ValueError(f"Неизвестный блок для заморозки: {n}")
        mods += table[n]
    return mods


def phase_score(m, loss_key):
    """Чем выше, тем лучше: по какой метрике выбирать лучшую эпоху в фазе."""
    s = {"class": m["auc"], "reg": m["r2_drug_macro"], "both": m["auc"] + m["r2_drug_macro"]}[loss_key]
    return -np.inf if s is None or np.isnan(s) else float(s)


def make_scheduler(optimizer, kind, steps_total):
    if kind != "cosine":
        return None
    warm = max(1, int(0.03 * steps_total))

    def f(s):
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, steps_total - warm))))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, f)


def run_phase(model, optimizer, scheduler, X, y_c, y_r, y_m, epochs, batch_size, loss_key, device, frozen,
              val=None, patience=0, lambda_schedule=None, verbose=False, log_prefix="", pd_es=None):
    """y_m: маска наблюдённых доз (для потери регрессии).
    val = (X_val, yc_val_np, yr_val_np, dose_stats, reg_mask, dose_ok_val_np) или None.
    Если val задан и patience > 0: после каждой эпохи считается метрика фазы, в конце фазы
    восстанавливаются лучшие веса, обучение останавливается после patience эпох без улучшения."""
    n = X.size(0)
    best_score, best_state, best_epoch, bad = -np.inf, None, 0, 0
    use_es = val is not None and len(val[0]) > 0 and patience > 0
    for epoch in range(epochs):
        if lambda_schedule is not None:
            lo, hi = lambda_schedule
            model.lambda_reg = lo + (epoch / max(epochs - 1, 1)) * (hi - lo)
        model.train()
        for m in frozen:              # замороженные блоки: без dropout и без обновления статистик BatchNorm
            m.eval()
        perm = torch.randperm(n)
        total = 0.0
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            if len(idx) < 2:          # BatchNorm не работает на батче из 1 объекта
                continue
            xb, ycb, yrb, ymb = X[idx].to(device), y_c[idx].to(device), y_r[idx].to(device), y_m[idx].to(device)
            optimizer.zero_grad()
            out = model(xb, ycb, yrb, ymb)
            loss = out["loss"] if loss_key == "both" else out[f"loss_{loss_key}"]
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            total += loss.item()

        msg = ""
        if use_es:
            Xv, ycv, yrv, stats, reg_mask, okv = val
            Pv, Dv, Rv = predict(model, Xv, device, stats)
            mv, r2v = compute_metrics(Pv, Dv, Rv, ycv, yrv, reg_mask, dose_ok=okv)
            if pd_es is not None:
                update_per_drug_best(pd_es, model, device, stats, Pv, Rv, r2v, ycv, okv)
            score = phase_score(mv, loss_key)
            msg = f" | val auc={mv['auc']:.3f} r2_drug={mv['r2_drug_macro']:.3f}"
            if score > best_score + 1e-4:
                best_score, best_epoch, bad = score, epoch + 1, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
        if verbose:
            lam = f" | lambda_reg={model.lambda_reg:.3f}" if lambda_schedule else ""
            print(f"{log_prefix} epoch {epoch + 1:02d}/{epochs} | loss({loss_key})={total:.3f}{lam}{msg}")
        elif (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(f"{log_prefix} epoch {epoch + 1:02d}/{epochs}{msg} | {time.strftime('%H:%M:%S')}")
        if use_es and bad >= patience:
            print(f"{log_prefix} early stop на эпохе {epoch + 1}, лучшая {best_epoch}")
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_epoch


def update_per_drug_best(pd_es, model, device, stats, Pv, Rv, r2v, ycv, okv, min_obs=20):
    """--per-drug-es: для каждого препарата запоминаются предсказания (val и test) той эпохи, где его
    собственная метрика на внутреннем val лучшая: AUC для назначения, R2 для дозы (если на val есть хотя бы
    min_obs наблюдённых доз; иначе берётся последняя эпоха). Аналог ранней остановки XGBoost по препарату."""
    auc = np.array([roc_auc_score(ycv[:, k], Pv[:, k]) if 0 < ycv[:, k].sum() < len(ycv) else np.nan
                    for k in range(ycv.shape[1])])
    r2 = np.where(okv.sum(0) >= min_obs, np.asarray(r2v, dtype=float), np.nan)
    Pt, _, Rt = predict(model, pd_es["X_te"], device, stats)
    if "P_val" not in pd_es:
        pd_es.update(P_val=Pv.copy(), R_val=Rv.copy(), P_te=Pt.copy(), R_te=Rt.copy(),
                     auc=np.where(np.isnan(auc), -np.inf, auc), r2=np.where(np.isnan(r2), -np.inf, r2),
                     ep_auc=np.ones(len(auc), int), ep_r2=np.ones(len(auc), int), epoch=1)
        return
    pd_es["epoch"] += 1
    up_c = np.isnan(auc) | (auc > pd_es["auc"])
    up_r = np.isnan(r2) | (r2 > pd_es["r2"])
    pd_es["P_val"][:, up_c], pd_es["P_te"][:, up_c] = Pv[:, up_c], Pt[:, up_c]
    pd_es["R_val"][:, up_r], pd_es["R_te"][:, up_r] = Rv[:, up_r], Rt[:, up_r]
    pd_es["auc"] = np.where(up_c & ~np.isnan(auc), auc, pd_es["auc"])
    pd_es["r2"] = np.where(up_r & ~np.isnan(r2), r2, pd_es["r2"])
    pd_es["ep_auc"][up_c] = pd_es["epoch"]
    pd_es["ep_r2"][up_r] = pd_es["epoch"]


def train_with_schedule(model, X, y_c, y_r, y_m, schedule, device, args, val=None, verbose=False, pd_es=None):
    used = []
    for phase_idx, phase in enumerate(schedule, start=1):
        for p in model.parameters():
            p.requires_grad = True
        frozen = frozen_modules(model, phase.get("freeze"))
        for m in frozen:
            for p in m.parameters():
                p.requires_grad = False
        params = [p for p in model.parameters() if p.requires_grad]
        Opt = optim.AdamW if args.opt == "adamw" else optim.Adam
        optimizer = Opt(params, lr=args.lr, weight_decay=args.weight_decay)
        epochs = max(1, int(round(phase["epochs"] * args.epoch_scale)))
        steps = epochs * math.ceil(X.size(0) / args.batch_size)
        scheduler = make_scheduler(optimizer, args.sched, steps)
        best = run_phase(model, optimizer, scheduler, X, y_c, y_r, y_m, epochs, args.batch_size, phase["loss"],
                         device, frozen, val=val, patience=args.patience,
                         lambda_schedule=((phase["lambda_schedule"][0], args.lambda_reg)
                                          if phase.get("lambda_schedule") else None), verbose=verbose,
                         log_prefix=f"  [phase {phase_idx}]", pd_es=pd_es)
        used.append(best or epochs)
    for p in model.parameters():
        p.requires_grad = True
    return used


@torch.no_grad()
def predict_nn(model, X, device, bs=8192):
    model.eval()
    P, D, R = [], [], []
    for i in range(0, X.size(0), bs):
        out = model(X[i:i + bs].to(device))
        P.append(out["probs"].cpu())
        D.append(out["doses"].cpu())
        R.append(out["doses_raw"].cpu())
    return torch.cat(P).numpy(), torch.cat(D).numpy(), torch.cat(R).numpy()


# ============================================================
# НОРМИРОВКА ДОЗ (--normalize-doses)
# ============================================================
def dose_stats(yc, yr):
    """mean/std дозы каждого препарата по назначенным (считать только по train-части).
    yc здесь — маска наблюдённых доз (dose_ok), если она есть в датасете."""
    yc, yr = np.asarray(yc), np.asarray(yr)
    mu = np.array([yr[yc[:, k] == 1, k].mean() if (yc[:, k] == 1).any() else 1.0
                   for k in range(yr.shape[1])], dtype=np.float32)
    sd = np.array([yr[yc[:, k] == 1, k].std() if (yc[:, k] == 1).any() else 1.0
                   for k in range(yr.shape[1])], dtype=np.float32) + 1e-6
    return mu, sd


def to_z(yc, yr, stats):
    """Дозы назначенных -> z-оценки по препарату; у неназначенных 0 (при gamma=0 в потерю не входят)."""
    mu, sd = (torch.from_numpy(s) for s in stats)
    return torch.where(yc == 1, (yr - mu) / sd, torch.zeros_like(yr))


def predict(model, X, device, stats=None):
    """predict_nn + перевод z-оценок обратно в исходные единицы дозы (если stats заданы)."""
    P, D, R = predict_nn(model, X, device)
    if stats is not None:
        mu, sd = stats
        R = np.clip(R * sd + mu, 0, None)
        D = R * (P > 0.5)
    return P, D, R


def build_model(n_features, n_classes, model_kwargs, device):
    return ClassifierRegressorClassicMoE(input_dim=n_features, num_classes=n_classes, **model_kwargs).to(device)


def init_dose_prior(model, X, yr, ym, alpha_shrink=20.0, ridge=1e-3):
    """Стартовые веса --dose-prior и сдвиг головы дозы: МНК по каждому препарату на объектах с наблюдённой дозой
    (обучающая часть фолда; yr — те же цели, на которых учится сеть). Иначе веса растут с нуля и не успевают
    до early stopping."""
    dp = model.dose_prior
    idx, mask = dp.idx.cpu().numpy(), dp.mask.cpu().numpy()
    Xn, yn, mn = X.numpy(), yr.numpy(), ym.numpy() == 1
    w = np.zeros(idx.shape, dtype=np.float32)
    bias = model.regressor.bias if isinstance(model.regressor, nn.Linear) else model.regressor.b2
    b = bias.detach().cpu().numpy().copy()
    for k in range(idx.shape[0]):
        rows, cols = np.where(mn[:, k])[0], idx[k][mask[k] > 0]
        if len(rows) <= len(cols) + 1:
            continue
        A = np.column_stack([Xn[rows][:, cols], np.ones(len(rows))])
        # гребневая регрессия: признаки истории дозы (медиана, первая, последняя) почти совпадают, и обычный
        # МНК даёт огромные коэффициенты разных знаков -> прогноз взрывается на новых данных
        reg = ridge * len(rows) * np.eye(A.shape[1])
        reg[-1, -1] = 0.0                                         # свободный член не штрафуется
        coef = np.linalg.solve(A.T @ A + reg, A.T @ yn[rows, k])
        w[k, mask[k] > 0], b[k] = coef[:-1], coef[-1]
    with torch.no_grad():
        dp.w.copy_(torch.from_numpy(w))
        bias.copy_(torch.from_numpy(b))
    dv = model.dose_prior_val
    if dv is None:
        return
    with torch.no_grad():
        resid = yr - (dp(X) + bias)                                   # остаток после линейной поправки
        m = ym.float()
        S = torch.zeros_like(dv.w)
        N = torch.zeros_like(dv.w)
        K = dv.w.shape[0]
        for i in range(0, X.size(0), 32768):
            c = dv.combo(X[i:i + 32768])                              # (B, K)
            mm = m[i:i + 32768]
            kk = torch.arange(K).unsqueeze(0).expand_as(c)
            S.index_put_((kk.reshape(-1), c.reshape(-1)), (resid[i:i + 32768] * mm).reshape(-1), accumulate=True)
            N.index_put_((kk.reshape(-1), c.reshape(-1)), mm.reshape(-1), accumulate=True)
        dv.w.copy_(S / (N + alpha_shrink))
        if dv.pair:
            print(f"--note-prior: ячеек (пар значений) с наблюдениями — медиана по препаратам {int((N > 0).sum(1).median())}")


def fit_eval_model(X, yc, yr, ym, groups, seed, inner_seed, schedule, args, n_features, n_classes, device,
                   pd_es=None):
    """Внутренний split -> обучение (с early stopping) -> пороги на внутреннем val.
    X, yc, yr, ym — torch-тензоры обучающей части (ym — маска наблюдённых доз); groups — numpy."""
    fit, val = inner_split(groups, args.val_frac, inner_seed)
    fit_t, val_t = torch.as_tensor(fit), torch.as_tensor(val)
    yc_np, yr_np, ym_np = yc.numpy(), yr.numpy(), ym.numpy()
    set_seed(seed)                                      # одинаковая инициализация для всех стратегий
    model = build_model(n_features, n_classes, args.model_kwargs, device)
    model.init_class_balance(yc[fit_t])
    stats = dose_stats(ym_np[fit], yr_np[fit]) if args.normalize_doses else None
    yr_fit = to_z(ym[fit_t], yr[fit_t], stats) if stats is not None else yr[fit_t]
    if args.dose_prior_init:
        init_dose_prior(model, X[fit_t], yr_fit, ym[fit_t])
    val_pack = (X[val_t], yc_np[val], yr_np[val], stats, args.reg_mask, ym_np[val]) if len(val) else None
    used = train_with_schedule(model, X[fit_t], yc[fit_t], yr_fit, ym[fit_t], copy.deepcopy(schedule), device,
                               args, val=val_pack, verbose=args.verbose, pd_es=pd_es if len(val) else None)
    thr = None
    if len(val):
        if pd_es is not None and "P_val" in pd_es:
            P_val = pd_es["P_val"]
        else:
            P_val, _, _ = predict(model, X[val_t], device, stats)
        thr = tune_thresholds(yc_np[val], P_val)
    return model, stats, thr, fit, used


# ============================================================
# КРОСС-ВАЛИДАЦИЯ
# ============================================================
def run_cv(X, yc, yr, ym, groups, seed, args, n_features, n_classes, device, progress):
    folds = make_group_folds(groups, args.k_folds, seed)
    yc_np, yr_np, ym_np = yc.numpy(), yr.numpy(), ym.numpy()
    for strat_name in args.strategies:
        schedule = STRATEGIES[strat_name]
        print(f"\n=== seed {seed} | {strat_name} ===")
        for fold_idx, (tr, va) in enumerate(folds, start=1):
            if progress.skip(strat_name, seed, fold_idx):
                print(f"  fold {fold_idx}: уже посчитан, пропускаю")
                continue
            t0 = time.time()
            tr_t, va_t = torch.as_tensor(tr), torch.as_tensor(va)
            pd_es = {"X_te": X[va_t]} if args.per_drug_es else None
            model, stats, thr, fit, used = fit_eval_model(
                X[tr_t], yc[tr_t], yr[tr_t], ym[tr_t], groups[tr], seed + fold_idx, seed * 100 + fold_idx,
                schedule, args, n_features, n_classes, device, pd_es=pd_es)
            P_val, D_val, R_val = predict(model, X[va_t], device, stats)
            if pd_es is not None and "P_te" in pd_es:
                # Select epochs on INNER validation labels only, exactly as in the final run.
                # The outer fold contributes features for prediction, never labels for selection.
                m_global, _ = compute_metrics(P_val, D_val, R_val, yc_np[va], yr_np[va],
                                             args.reg_mask, thresholds=thr, dose_ok=ym_np[va])
                P_val, R_val = pd_es["P_te"], pd_es["R_te"]
                D_val = R_val * (P_val > 0.5)
                diagnostic = dict(strategy=strat_name, seed=int(seed), fold=fold_idx,
                                  protocol="per-drug-inner-val-v1",
                                  global_epoch_metrics=m_global,
                                  class_epochs=pd_es["ep_auc"].tolist(),
                                  dose_epochs=pd_es["ep_r2"].tolist())
                with open(os.path.join(args.out, "cv_selection.jsonl"), "a") as f:
                    f.write(json.dumps(diagnostic) + "\n")
                print(f"  per-drug CV: median epoch AUC={np.median(pd_es['ep_auc']):g}, "
                      f"R2={np.median(pd_es['ep_r2']):g}; global epoch: {fmt_metrics(m_global)}")
            m_val, _ = compute_metrics(P_val, D_val, R_val, yc_np[va], yr_np[va],
                                       args.reg_mask, thresholds=thr, dose_ok=ym_np[va],
                                       ref_idx=args.ref_idx)
            tr_fit = tr[fit]
            m_tr, _ = compute_metrics(*predict(model, X[torch.as_tensor(tr_fit)], device, stats),
                                      yc_np[tr_fit], yr_np[tr_fit], args.reg_mask, thresholds=thr,
                                      dose_ok=ym_np[tr_fit], ref_idx=args.ref_idx)
            row = {"strategy": strat_name, "seed": seed, "fold": fold_idx}
            row.update({f"val_{k}": v for k, v in m_val.items()})
            row.update({f"train_{k}": v for k, v in m_tr.items()})
            dt = time.time() - t0
            eta = progress.save(row, dt)
            print(f"  fold {fold_idx}: {fmt_metrics(m_val)} (train auc={m_tr['auc']:.3f} "
                  f"r2_drug={m_tr['r2_drug_macro']:.3f}) epochs={used} [{dt:.0f}s] | {eta}")


# ============================================================
# КУСОЧНО-ЛИНЕЙНОЕ КОДИРОВАНИЕ ЧИСЛОВЫХ ПРИЗНАКОВ (--bin-numeric)
# ============================================================
def add_numeric_bins(d, n_bins, min_unique=10, sample=50000):
    """К числовым признакам (больше min_unique разных значений) дописывает кусочно-линейное кодирование по
    квантильным интервалам train (Gorishniy et al., 2022): для интервала [b_{t-1}, b_t] значение
    clip((x - b_{t-1}) / (b_t - b_{t-1}), 0, 1). Линейный слой поверх такого кодирования — кусочно-линейная
    функция признака, как пороги в деревьях. Границы считаются только по train. Меняет d на месте."""
    Xtr, Xte, names = d["X_train"], d["X_test"], list(d["meta"]["feature_names"])
    sub = Xtr[:sample]
    new_tr, new_te, new_names = [], [], []
    for j in range(Xtr.shape[1]):
        if len(np.unique(sub[:, j])) <= min_unique:
            continue
        edges = np.unique(np.quantile(Xtr[:, j], np.linspace(0, 1, n_bins + 1)))
        if len(edges) < 3:
            continue
        lo, hi = edges[:-1], edges[1:]
        for X, out in ((Xtr, new_tr), (Xte, new_te)):
            out.append(np.clip((X[:, j:j + 1] - lo) / (hi - lo), 0, 1).astype(np.float32))
        new_names += [f"{names[j]}__bin{t}" for t in range(len(lo))]
    if new_names:
        d["X_train"] = np.hstack([Xtr] + new_tr)
        d["X_test"] = np.hstack([Xte] + new_te)
        d["meta"]["feature_names"] = names + new_names
        d["meta"]["n_features"] = d["X_train"].shape[1]
    return len(new_names)


# ============================================================
# MAIN
# ============================================================
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ds4_adm24.npz")
    ap.add_argument("--strategies", nargs="+", default=["joint"], help="имена стратегий или 'all'")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--patients", type=int, default=20000, help="число пациентов из train; 0 = все")
    ap.add_argument("--k-folds", type=int, default=5, help="0 = без кросс-валидации, только финальный тест")
    ap.add_argument("--save-preds", action="store_true",
                    help="сохранить предсказания на test в <out>/test_preds_nn.npz (для bucket_report.py)")
    ap.add_argument("--arch", choices=list(ARCH_PRESETS), default="base",
                    help="base = сеть из статьи; wide = 512-256-128, AdamW + cosine (лучше на MIMIC)")
    ap.add_argument("--backbone", choices=["moe", "resnet"], default="moe",
                    help="moe: DrugMoE; resnet: residual tabular network without mixture of experts")
    ap.add_argument("--residual-width", type=int, default=512)
    ap.add_argument("--residual-depth", type=int, default=3)
    ap.add_argument("--hidden", nargs="+", type=int, default=None, help="размеры слоёв энкодера (переопределяет --arch)")
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--dose-head", choices=["linear", "mlp"], default=None)
    ap.add_argument("--num-experts", type=int, default=4)
    ap.add_argument("--moe", choices=["classic", "mmoe"], default="classic",
                    help="classic: один гейт на обе задачи (как в статье); mmoe: свой гейт у назначения и у дозы")
    ap.add_argument("--dose-skip", action="store_true",
                    help="голова дозы получает и исходные признаки (прошлая доза, вес и т.п.), а не только латент")
    ap.add_argument("--dose-prior", action="store_true",
                    help="доза препарата X = голова дозы + линейная поправка на prior_rx_X и prior_dose_X")
    ap.add_argument("--dose-covariates", action="store_true",
                    help="в поправку --dose-prior добавить общие клинические признаки DOSE_COVARIATES (вес, почки, ...)")
    ap.add_argument("--dose-prior-init", action="store_true",
                    help="--dose-prior со стартовыми весами из МНК на train-фолде (включает --dose-prior)")
    ap.add_argument("--class-skip", action="store_true",
                    help="линейный путь признаки -> логиты назначения в обход энкодера (wide & deep)")
    ap.add_argument("--class-local-width", type=int, default=0,
                    help="small own-drug nonlinear prescription head; 0 disables it")
    ap.add_argument("--class-balance-power", type=float, default=0.0,
                    help="positive-class weighting exponent for prescription BCE; 0 disables it")
    ap.add_argument("--dose-wide", action="store_true",
                    help="линейный путь признаки -> доза в обход энкодера, старт с нуля")
    ap.add_argument("--bin-numeric", type=int, default=0,
                    help="кусочно-линейное кодирование числовых признаков по N квантильным интервалам (0 = выкл)")
    ap.add_argument("--per-drug-es", action="store_true",
                    help="в CV и на финальном тесте: своя лучшая эпоха по препарату на внутреннем val")
    ap.add_argument("--dose-prior-onehot", type=int, default=0,
                    help="добавка к дозе по M частым точным значениям прошлой дозы препарата (0 = выкл; включает "
                         "--dose-prior-init)")
    ap.add_argument("--note-prior", action="store_true",
                    help="поправка дозы по ПАРЕ точных значений (прошлая доза, доза при выписке) — датасет с note_dose_*")
    ap.add_argument("--prior-dose-feature", default="prior_dose",
                    help="префикс признака прошлой дозы для --dose-prior-onehot (prior_dose или prior_lastdose)")
    ap.add_argument("--history", action="store_true",
                    help="последовательность прошлых госпитализаций (датасет, собранный с --export-history)")
    ap.add_argument("--history-len", type=int, default=5, help="сколько последних прошлых госпитализаций брать")
    ap.add_argument("--opt", choices=["adam", "adamw"], default=None)
    ap.add_argument("--sched", choices=["none", "cosine"], default=None)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--epoch-scale", type=float, default=1.0,
                    help="множитель числа эпох во всех фазах (при --patience это максимум)")
    ap.add_argument("--val-frac", type=float, default=0.1,
                    help="доля пациентов train-фолда во внутренний val (early stopping + пороги); 0 = выкл")
    ap.add_argument("--patience", type=int, default=8, help="эпох без улучшения до остановки фазы; 0 = выкл")
    ap.add_argument("--lambda-reg", type=float, default=0.5,
                    help="вес регрессионной потери (в joint_curriculum — значение, до которого вес растёт)")
    ap.add_argument("--gamma", type=float, default=0.0,
                    help="вес штрафа за дозы у неназначенных (0 для MIMIC; в синтетике было 0.5)")
    ap.add_argument("--min-dose-cv", type=float, default=0.1,
                    help="препараты с CV дозы ниже порога исключаются из R2 по препаратам")
    ap.add_argument("--normalize-doses", action="store_true",
                    help="обучать регрессор на z-оценках дозы по каждому препарату (mean/std по train-фолду); "
                         "метрики считаются в исходных единицах")
    ap.add_argument("--device", default="cpu", help="cpu или mps (для этой сети cpu обычно быстрее)")
    ap.add_argument("--final-strategy", default="joint_curriculum")
    ap.add_argument("--no-test", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out", default="results/tmp", help="папка эксперимента для csv")
    ap.add_argument("--resume", action="store_true",
                    help="продолжить: пропустить фолды, уже записанные в <out>/cv_raw.csv")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    args.dose_prior_init = args.dose_prior_init or args.dose_prior_onehot > 0
    args.dose_prior = args.dose_prior or args.dose_prior_init or args.dose_covariates

    pre = ARCH_PRESETS[args.arch]
    for k in ["dropout", "dose_head", "opt", "sched", "lr", "weight_decay"]:
        if getattr(args, k) is None:
            setattr(args, k, pre[k])
    hidden = tuple(args.hidden) if args.hidden else pre["hidden"]
    args.model_kwargs = dict(hidden_dims=hidden, num_experts=args.num_experts, dropout=args.dropout,
                             lambda_reg=args.lambda_reg, gamma=args.gamma,
                             linear_dose=args.normalize_doses, act=pre["act"],
                             use_logits=pre["use_logits"], dose_head=args.dose_head,
                             moe=args.moe, dose_skip=args.dose_skip, class_skip=args.class_skip,
                             dose_wide=args.dose_wide)
    if args.normalize_doses and args.gamma > 0:
        raise ValueError("--normalize-doses работает только с --gamma 0: в z-шкале 0 означает среднюю дозу, "
                         "а не 'не назначен'")
    if args.strategies == ["all"]:
        args.strategies = list(STRATEGIES)
    unknown = [s for s in args.strategies + [args.final_strategy] if s not in STRATEGIES]
    if unknown:
        raise ValueError(f"Неизвестные стратегии: {unknown}. Доступны: {list(STRATEGIES)}")
    if args.class_local_width < 0 or not 0 <= args.class_balance_power <= 1:
        raise ValueError("--class-local-width must be >= 0 and --class-balance-power must be in [0, 1]")
    if args.class_balance_power > 0 and not args.model_kwargs["use_logits"]:
        raise ValueError("--class-balance-power requires --arch wide (BCE with logits)")
    if args.residual_width <= 0 or args.residual_depth <= 0:
        raise ValueError("Residual width and depth must be positive")
    args.model_kwargs.update(class_balance_power=args.class_balance_power, backbone=args.backbone,
                             residual_width=args.residual_width, residual_depth=args.residual_depth)
    return args


def save_run_config(args):
    """Record effective settings and source hashes; do not mix pre-fix CV with corrected CV on resume."""
    protocol = "per-drug-inner-val-v1" if args.per_drug_es else "global-inner-val-v1"
    path = os.path.join(args.out, "run_config.json")
    if args.per_drug_es and (args.val_frac <= 0 or args.patience <= 0):
        raise ValueError("--per-drug-es requires --val-frac > 0 and --patience > 0")
    if args.resume and args.per_drug_es and os.path.exists(os.path.join(args.out, "cv_raw.csv")):
        old = json.load(open(path)) if os.path.exists(path) else {}
        if old.get("cv_selection_protocol") != protocol:
            raise ValueError("Existing CV predates the per-drug selection fix. Use a new --out directory.")
    source_hashes = {}
    for name in ("train_nn.py", "common.py"):
        with open(os.path.join(os.path.dirname(__file__), name), "rb") as f:
            source_hashes[name] = hashlib.sha256(f.read()).hexdigest()
    st = os.stat(args.data)
    record = dict(schema_version=1, created_at_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                  argv=sys.argv, arguments=vars(args).copy(), source_sha256=source_hashes,
                  cv_selection_protocol=protocol, train_metrics_protocol="single-global-epoch",
                  data=dict(path=os.path.abspath(args.data), size=st.st_size, mtime_ns=st.st_mtime_ns))
    with open(path, "w") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)


def main():
    args = parse_args()
    save_run_config(args)
    device = torch.device(args.device)

    d = load_dataset(args.data)
    if d["meta"].get("development_only") and not args.no_test:
        raise ValueError("This training-only development subset requires --no-test")
    if args.bin_numeric > 0:
        print(f"--bin-numeric {args.bin_numeric}: добавлено признаков: {add_numeric_bins(d, args.bin_numeric)}")
    meta = d["meta"]
    drugs = meta["top_drugs"]
    n_features, n_classes = meta["n_features"], meta["n_classes"]
    args.reg_mask, excluded = reg_mask_from_meta(meta, args.min_dose_cv)
    args.ref_idx = ref_idx_from_meta(meta)
    if args.class_local_width:
        positions = {name: i for i, name in enumerate(meta["feature_names"])}
        local_idx = [[positions.get(f"{prefix}_{drug}", -1) for prefix in CLASS_LOCAL_PREFIXES] for drug in drugs]
        args.model_kwargs.update(class_local_idx=local_idx, class_local_width=args.class_local_width)
        print(f"--class-local-width {args.class_local_width}: own-drug feature counts "
              f"min={min(sum(j >= 0 for j in ids) for ids in local_idx)}, "
              f"max={max(sum(j >= 0 for j in ids) for ids in local_idx)}")
    if args.dose_prior:
        pos = {f: i for i, f in enumerate(meta["feature_names"])}
        shared = [pos.get(f, -1) for f in DOSE_COVARIATES] if args.dose_covariates else []
        # prior_firstdose_X / prior_lastdose_X есть только в датасетах, собранных с --prior-dose-extra
        own = ("prior_rx", "prior_dose", "prior_firstdose", "prior_lastdose") + (("note_rx", "note_dose")
                                                                                if args.note_prior else ())
        prior_idx = [[pos.get(f"{o}_{dr}", -1) for o in own] + shared for dr in drugs]
        args.model_kwargs["dose_prior_idx"] = prior_idx
        if args.dose_prior_onehot > 0:
            vidx = [pos.get(f"{args.prior_dose_feature}_{dr}", -1) for dr in drugs]
            vals = prior_dose_values(d["X_train"], vidx, args.dose_prior_onehot)
            args.model_kwargs["dose_prior_vals"] = (vidx, vals)
            if args.note_prior:
                nidx = [pos.get(f"note_dose_{dr}", -1) for dr in drugs]
                args.model_kwargs["dose_prior_vals"] = (vidx, vals, nidx,
                                                        prior_dose_values(d["X_train"], nidx, args.dose_prior_onehot))
                print(f"--note-prior: доза при выписке (note_dose_X) найдена у {sum(i >= 0 for i in nidx)} препаратов")
            print(f"--dose-prior-onehot {args.dose_prior_onehot}: признак {args.prior_dose_feature}_X найден у "
                  f"{sum(i >= 0 for i in vidx)}/{len(drugs)} препаратов")
        print(f"--dose-prior: признаки найдены у {sum(min(p[:2]) >= 0 for p in prior_idx)}/{len(drugs)} препаратов")
        if args.dose_covariates:
            missing = [f for f, i in zip(DOSE_COVARIATES, shared) if i < 0]
            print(f"--dose-covariates: {len(shared) - len(missing)}/{len(shared)} признаков" +
                  (f", нет в датасете: {missing}" if missing else ""))

    if args.history:
        L = min(args.history_len, d["hist_idx_train"].shape[1])
        rx_h, dose_h, adm_h, hcols, notes_h = history_buffers(d, L)
        args.model_kwargs["history"] = dict(n_main=n_features, L=L, rx=rx_h, dose_z=dose_h, adm=adm_h, notes=notes_h)
        if notes_h is not None:
            print(f"--history: + список выписки из эпикризов (есть у {notes_h['has'].mean():.3f} госпитализаций таблицы)")
        d["X_train"] = np.hstack([d["X_train"], hcols["train"]])
        d["X_test"] = np.hstack([d["X_test"], hcols["test"]])
        print(f"--history: {L} прошлых госпитализаций, таблица {rx_h.shape[0]} x ({rx_h.shape[1]} препаратов, "
              f"{adm_h.shape[1]} признаков госпитализации); с историей train: {(hcols['train'][:, 0] >= 0).mean():.3f}")
    g_all = d["groups_train"]
    idx = subsample_idx(g_all, args.patients)
    X = torch.from_numpy(d["X_train"][idx] if len(idx) < len(d["X_train"]) else d["X_train"]).float()
    d["X_train"] = None                       # память: дальше нужен только тензор X (на 300 препаратах это ~3-4 ГБ)
    yc = torch.from_numpy(d["y_class_train"][idx]).float()
    yr = torch.from_numpy(d["y_reg_train"][idx]).float()
    ym = torch.from_numpy(get_dose_ok(d, "train", idx)).float()
    groups = g_all[idx]

    print(f"Данные: {args.data} | {X.shape[0]} госпитализаций, {len(np.unique(groups))} пациентов, "
          f"{n_features} признаков, {n_classes} препаратов | device={device}")
    print(f"Стратегии: {args.strategies} | seeds: {args.seeds}")
    shown = {k: v for k, v in args.model_kwargs.items()
             if k not in ("dose_prior_idx", "dose_prior_vals", "history", "class_local_idx")}
    print(f"arch={args.arch} {shown} dose_prior={args.dose_prior} | opt={args.opt} lr={args.lr} wd={args.weight_decay} "
          f"sched={args.sched} bs={args.batch_size} epoch_scale={args.epoch_scale}")
    print(f"inner val={args.val_frac} patience={args.patience} | lambda_reg={args.lambda_reg} gamma={args.gamma} "
          f"normalize_doses={args.normalize_doses} | R2 по препаратам по {int(args.reg_mask.sum())}/{n_classes} "
          f"(CV дозы >= {args.min_dose_cv}); исключены: {excluded}")

    raw_path = f"{args.out}/cv_raw.csv"
    done = load_done(raw_path, args.resume)
    total = len(args.seeds) * len(args.strategies) * args.k_folds
    progress = Progress(raw_path, total, done)
    print(f"Всего фолдов: {total}. Каждый готовый фолд сразу дописывается в {raw_path}.")

    if args.k_folds > 0:
        for seed in args.seeds:
            run_cv(X, yc, yr, ym, groups, seed, args, n_features, n_classes, device, progress)

        df = pd.read_csv(raw_path)
        df = df[df["strategy"].isin(args.strategies) & df["seed"].isin(args.seeds)]
        stats, pretty, note = summarize(df)
        stats.to_csv(f"{args.out}/cv_summary.csv")
        print(f"\n===== Кросс-валидация: {note} =====")
        print(pretty.to_string())

    if not args.no_test:
        seed = args.seeds[0]
        X_te = torch.from_numpy(d["X_test"]).float()
        yc_te, yr_te = d["y_class_test"].astype(np.float32), d["y_reg_test"].astype(np.float32)
        ok_te = get_dose_ok(d, "test")
        print(f"\n===== Финальный тест: {X_te.shape[0]} госпитализаций "
              f"({args.final_strategy}, обучение на всей подвыборке train, seed={seed}) =====")
        t0 = time.time()
        pd_es = {"X_te": X_te} if args.per_drug_es else None
        model, stats_d, thr, _, used = fit_eval_model(
            X, yc, yr, ym, groups, seed, seed * 100, STRATEGIES[args.final_strategy], args,
            n_features, n_classes, device, pd_es=pd_es)
        P_nn, D_nn, R_nn = predict(model, X_te, device, stats_d)
        if pd_es is not None and "P_te" in pd_es:
            m0, _ = compute_metrics(P_nn, D_nn, R_nn, yc_te, yr_te, args.reg_mask, thresholds=thr, dose_ok=ok_te)
            print(f"  без --per-drug-es (одна эпоха на все препараты): {fmt_metrics(m0)}")
            print(f"  лучшая эпоха по препаратам: AUC — медиана {int(np.median(pd_es['ep_auc']))}, "
                  f"R2 — медиана {int(np.median(pd_es['ep_r2']))} (из {pd_es['epoch']})")
            P_nn, R_nn = pd_es["P_te"], pd_es["R_te"]
            D_nn = R_nn * (P_nn > 0.5)
        if args.save_preds:
            np.savez_compressed(f"{args.out}/test_preds_nn.npz", P=P_nn, R=R_nn,
                                thr=thr if thr is not None else np.full(n_classes, 0.5, np.float32))
        m, pdr = compute_metrics(P_nn, D_nn, R_nn, yc_te, yr_te, args.reg_mask, thresholds=thr, dose_ok=ok_te,
                                 ref_idx=args.ref_idx)
        print(f"  готово [{time.time() - t0:.0f}s], эпохи по фазам: {used}")

        test_df = pd.DataFrame([{"model": args.final_strategy, **m}]).set_index("model")
        test_df.to_csv(f"{args.out}/test_metrics.csv")
        print("\nМетрики на test:")
        print(test_df.round(4).to_string())

        pos = ok_te == 1
        pd_df = pd.DataFrame({args.final_strategy: pdr}, index=drugs)
        pd_df["dose_cv_train"] = [meta["dose_info"][dr]["cv"] for dr in drugs]
        pd_df["freq_train"] = d["y_class_train"].mean(axis=0)
        pd_df["in_r2_metric"] = args.reg_mask
        pd_df["threshold"] = thr if thr is not None else np.nan
        pd_df["true_mean_assigned"] = [yr_te[pos[:, k], k].mean() for k in range(n_classes)]
        pd_df["pred_mean_assigned"] = [R_nn[pos[:, k], k].mean() for k in range(n_classes)]
        pd_df.to_csv(f"{args.out}/test_r2_per_drug.csv")
        print("\nR2 по препаратам на test (истинно назначенные, doses_raw):")
        print(pd_df.round(3).to_string())

    print(f"\nГотово. XGBoost baseline запускайте отдельно (тот же --val-frac): "
          f"python train_xgb.py --data {args.data} --seeds {' '.join(map(str, args.seeds))} "
          f"--patients {args.patients} --val-frac {args.val_frac} --out {args.out}")


if __name__ == "__main__":
    main()
