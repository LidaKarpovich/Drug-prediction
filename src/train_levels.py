"""
DrugMoE с дозой как выбором уровня: общий энкодер + MoE, голова назначения (K логитов) и голова уровня дозы
(K x C логитов, C = N_TOP стандартных доз + «другая»). Метки уровня — src/build_dose_levels.py.

    python src/train_levels.py --data data/ds6_adm24_300.npz --levels data/ds6_dose_levels.npz --out results/ds6_levels/nn_s42

Обучение: обе потери сразу, вес потери дозы растёт от 0 до --lambda-level (joint_curriculum); cosine, без ранней
остановки; для каждого препарата берётся эпоха, лучшая для него на внутреннем val (AUC назначения / точность
уровня) — как своя ранняя остановка у XGBoost по препарату.
Пишет <out>/test_metrics.csv, per_drug.csv и test_preds_levels.npz (P — вероятности назначения, L — класс уровня).
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from common import inner_split, line_buffered_output, load_dataset, prf_macro, tune_thresholds
from levels_metrics import level_metrics
from train_nn import ClassicMoE, HistoryEncoder, MLPBlock, add_numeric_bins, history_buffers, make_scheduler, set_seed

line_buffered_output()


class LevelPrior(nn.Module):
    """Поправка логитов уровня на собственную историю препарата: «какая доза была в прошлый раз».
    Признак prior_dose_X переводится в one-hot по M самым частым его значениям на train (точное совпадение;
    одно из них — «раньше не назначался») + «другое значение»; у каждого значения свои веса на классы.
    Плюс линейные веса на prior_rx_X и prior_dose_X."""

    def __init__(self, idx_rx, idx_dose, vals, n_levels):
        super().__init__()
        idx_rx, idx_dose = torch.as_tensor(idx_rx), torch.as_tensor(idx_dose)       # (K,), -1 = признака нет
        self.register_buffer("idx_rx", idx_rx.clamp(min=0))
        self.register_buffer("idx_dose", idx_dose.clamp(min=0))
        self.register_buffer("has_rx", (idx_rx >= 0).float())
        self.register_buffer("has_dose", (idx_dose >= 0).float())
        self.register_buffer("vals", torch.as_tensor(vals, dtype=torch.float32))    # (K, M), пустые = 1e9
        K, M = self.vals.shape
        self.w_val = nn.Parameter(torch.zeros(K, M + 1, n_levels))
        self.w_lin = nn.Parameter(torch.zeros(K, 2, n_levels))

    def onehot(self, x):
        xd = x[:, self.idx_dose]
        oh = ((xd.unsqueeze(-1) - self.vals).abs() < 1e-4).float()
        oh = torch.cat([oh, 1 - oh.sum(-1, keepdim=True).clamp(max=1)], -1)
        return oh * self.has_dose.view(1, -1, 1), xd

    def forward(self, x):
        oh, xd = self.onehot(x)
        lin = torch.stack([x[:, self.idx_rx] * self.has_rx, xd * self.has_dose], -1)
        return torch.einsum("bkm,kmc->bkc", oh, self.w_val) + torch.einsum("bkm,kmc->bkc", lin, self.w_lin)


def prior_values(Xfit, idx_dose, M):
    """По препарату: M самых частых значений признака prior_dose_X на обучающей части."""
    vals = np.full((len(idx_dose), M), 1e9, np.float32)
    for k, j in enumerate(idx_dose):
        if j < 0:
            continue
        u, c = np.unique(Xfit[:, j], return_counts=True)
        top = u[np.argsort(-c)[:M]]
        vals[k, :len(top)] = top
    return vals


@torch.no_grad()
def init_level_prior(model, X, lv, alpha=20.0, bs=32768):
    """Старт «как в прошлый раз»: смещение головы уровня = лог-доля класса у препарата, веса значения прошлой
    дозы = лог-отношение доли класса при этом значении к общей доле (сглаживание alpha). Аналог --dose-prior-init."""
    lp = model.level_prior
    K, M1, C = lp.w_val.shape
    N, full = torch.zeros(K, M1, C), torch.zeros(K, C)
    for i in range(0, X.size(0), bs):
        oh, _ = lp.onehot(X[i:i + bs])
        t = lv[i:i + bs]
        tc = F.one_hot(t.clamp(min=0), C).float() * (t >= 0).unsqueeze(-1)
        N += torch.einsum("bkm,bkc->kmc", oh, tc)
        full += tc.sum(0)
    p = (full + 1e-3) / (full.sum(-1, keepdim=True) + C * 1e-3)
    pm = (N + alpha * p.unsqueeze(1)) / (N.sum(-1, keepdim=True) + alpha)
    lp.w_val.copy_(torch.log(pm) - torch.log(p).unsqueeze(1))
    model.level_head.bias.copy_(torch.log(p).reshape(-1))


class LevelPriorPair(nn.Module):
    """--note-prior: как LevelPrior, но ключ — ПАРА точных значений (доза в прошлый раз в стационаре, доза в списке
    выписки последнего эпикриза; у каждого M частых значений + «другое»): своя поправка на классы для каждой пары
    у каждого препарата. Старт — сглаженные частоты классов по паре (как делают деревья с двумя признаками)."""

    def __init__(self, a, b, n_levels):
        super().__init__()
        self.a, self.b = a, b                       # (idx_rx, idx_dose, vals) для двух источников
        for nm, (irx, idose, vals) in (("a", a), ("b", b)):
            irx, idose = torch.as_tensor(irx), torch.as_tensor(idose)
            self.register_buffer(f"{nm}_irx", irx.clamp(min=0))
            self.register_buffer(f"{nm}_idose", idose.clamp(min=0))
            self.register_buffer(f"{nm}_hrx", (irx >= 0).float())
            self.register_buffer(f"{nm}_hdose", (idose >= 0).float())
            self.register_buffer(f"{nm}_vals", torch.as_tensor(vals, dtype=torch.float32))
        K, M1 = self.a_vals.shape
        M2 = self.b_vals.shape[1]
        self.M1, self.M2 = M1 + 1, M2 + 1
        self.w_val = nn.Parameter(torch.zeros(K, self.M1 * self.M2, n_levels))
        self.w_lin = nn.Parameter(torch.zeros(K, 4, n_levels))

    def _index(self, x, nm):
        xd = x[:, getattr(self, f"{nm}_idose")]
        vals = getattr(self, f"{nm}_vals")
        hit = (xd.unsqueeze(-1) - vals).abs() < 1e-4                       # (B, K, M)
        idx = torch.where(hit.any(-1), hit.float().argmax(-1), torch.full_like(xd, vals.shape[1], dtype=torch.long))
        idx = idx * getattr(self, f"{nm}_hdose").long()                      # нет признака -> 0
        return idx, xd

    def combo(self, x):
        ia, xa = self._index(x, "a")
        ib, xb = self._index(x, "b")
        return ia * self.M2 + ib, xa, xb

    def forward(self, x):
        c, xa, xb = self.combo(x)
        K = c.shape[1]
        w = self.w_val[torch.arange(K, device=x.device).unsqueeze(0), c]      # (B, K, C)
        lin = torch.stack([x[:, self.a_irx] * self.a_hrx, xa * self.a_hdose,
                           x[:, self.b_irx] * self.b_hrx, xb * self.b_hdose], -1)
        return w + torch.einsum("bkm,kmc->bkc", lin, self.w_lin)


@torch.no_grad()
def init_level_prior_pair(model, X, lv, alpha=20.0, bs=32768):
    lp = model.level_prior
    K, MM, C = lp.w_val.shape
    N, full = torch.zeros(K, MM, C), torch.zeros(K, C)
    ar = torch.arange(K)
    for i in range(0, X.size(0), bs):
        c, _, _ = lp.combo(X[i:i + bs])
        t = lv[i:i + bs]
        tc = F.one_hot(t.clamp(min=0), C).float() * (t >= 0).unsqueeze(-1)    # (B, K, C)
        N.index_put_((ar.unsqueeze(0).expand_as(c).reshape(-1), c.reshape(-1)), tc.reshape(-1, C), accumulate=True)
        full += tc.sum(0)
    p = (full + 1e-3) / (full.sum(-1, keepdim=True) + C * 1e-3)
    pm = (N + alpha * p.unsqueeze(1)) / (N.sum(-1, keepdim=True) + alpha)
    lp.w_val.copy_(torch.log(pm) - torch.log(p).unsqueeze(1))
    model.level_head.bias.copy_(torch.log(p).reshape(-1))
    print(f"--note-prior: пар значений с наблюдениями — медиана по препаратам {int((N.sum(-1) > 0).sum(1).median())}")


class DrugMoELevels(nn.Module):
    def __init__(self, input_dim, hidden, n_drugs, n_levels, num_experts, dropout, prior, class_skip=True, history=None):
        super().__init__()
        self.K, self.C = n_drugs, n_levels
        # history: энкодер прошлых госпитализаций (как в train_nn --history); добавки к логиту и к C логитам уровня
        self.history = HistoryEncoder(latent=hidden[-1], n_out=1 + n_levels, **history) if history is not None else None
        if self.history is not None:
            input_dim = history["n_main"]
        self.feature_extractor = MLPBlock([input_dim] + list(hidden), dropout=dropout, act="relu")
        latent = hidden[-1]
        self.moe = ClassicMoE(latent, latent * 2, num_experts)
        self.classifier = nn.Linear(latent, n_drugs)
        self.class_skip = nn.Linear(input_dim, n_drugs, bias=False) if class_skip else None
        if self.class_skip is not None:
            nn.init.zeros_(self.class_skip.weight)
        self.level_head = nn.Linear(latent, n_drugs * n_levels)
        if prior is not None and len(prior) == 2:
            self.level_prior = LevelPriorPair(prior[0], prior[1], n_levels)
        else:
            self.level_prior = LevelPrior(*prior, n_levels) if prior is not None else None

    def forward(self, x):
        xm = x if self.history is None else x[:, :self.history.n_main]
        h = self.feature_extractor(xm)
        if self.history is not None:
            ctx, off_c, off_l = self.history(x, h)
            h = h + ctx
        z, _ = self.moe(h)
        logit_c = self.classifier(z)
        if self.class_skip is not None:
            logit_c = logit_c + self.class_skip(xm)
        logit_l = self.level_head(z).view(-1, self.K, self.C)
        if self.history is not None:
            logit_c = logit_c + off_c
            logit_l = logit_l + off_l
        if self.level_prior is not None:
            logit_l = logit_l + self.level_prior(x)
        return logit_c, logit_l


@torch.no_grad()
def predict(model, X, device, bs=8192):
    model.eval()
    P, L = [], []
    for i in range(0, X.size(0), bs):
        lc, ll = model(X[i:i + bs].to(device))
        P.append(torch.sigmoid(lc).cpu())
        L.append(ll.argmax(-1).to(torch.int8).cpu())
    return torch.cat(P).numpy(), torch.cat(L).numpy()


def per_drug_auc(y, p):
    return np.array([roc_auc_score(y[:, k], p[:, k]) if 0 < y[:, k].sum() < len(y) else np.nan
                     for k in range(y.shape[1])])


def per_drug_acc(lv, pred, min_obs=30):
    has = lv >= 0
    n = has.sum(0)
    acc = ((pred == lv) & has).sum(0) / np.maximum(n, 1)
    return np.where(n >= min_obs, acc, np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--levels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hidden", nargs="+", type=int, default=[1024, 512, 256])
    ap.add_argument("--num-experts", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lambda-level", type=float, default=0.3, help="вес потери уровня дозы в конце обучения")
    ap.add_argument("--bin-numeric", type=int, default=8)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--no-class-skip", action="store_true")
    ap.add_argument("--no-level-prior", action="store_true")
    ap.add_argument("--no-prior-init", action="store_true", help="не задавать стартовые веса «как в прошлый раз»")
    ap.add_argument("--prior-values", type=int, default=10, help="сколько частых значений прошлой дозы различать")
    ap.add_argument("--note-prior", action="store_true",
                    help="поправка уровня по паре (доза в прошлый раз, доза в списке выписки) — датасет с note_dose_*")
    ap.add_argument("--history", action="store_true", help="энкодер прошлых госпитализаций (датасет с --export-history)")
    ap.add_argument("--history-len", type=int, default=5)
    ap.add_argument("--patients", type=int, default=0, help="подвыборка пациентов train (0 = все), для отладки")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = torch.device("cpu")

    d = load_dataset(a.data)
    if a.bin_numeric > 0:
        print(f"--bin-numeric {a.bin_numeric}: добавлено признаков: {add_numeric_bins(d, a.bin_numeric)}")
    meta = d["meta"]
    drugs, names = meta["top_drugs"], meta["feature_names"]
    z = np.load(a.levels, allow_pickle=False)
    lmeta = json.loads(str(z["meta_json"]))
    assert lmeta["drugs"] == drugs
    C = lmeta["n_top"] + 1
    in_metric = np.array([lmeta["info"][dr]["in_metric"] for dr in drugs])
    lv_tr_all, lv_te = z["lvl_train"], z["lvl_test"]

    hist = None
    if a.history:
        Lh = min(a.history_len, d["hist_idx_train"].shape[1])
        rx_h, dose_h, adm_h, hcols, notes_h = history_buffers(d, Lh)
        hist = dict(n_main=d["X_train"].shape[1], L=Lh, rx=rx_h, dose_z=dose_h, adm=adm_h, notes=notes_h)
        d["X_train"] = np.hstack([d["X_train"], hcols["train"]])
        d["X_test"] = np.hstack([d["X_test"], hcols["test"]])
        print(f"--history: {Lh} прошлых госпитализаций; с историей train: {(hcols['train'][:, 0] >= 0).mean():.3f}")
    g = d["groups_train"]
    rows = np.arange(len(g))
    if a.patients > 0:
        keep = np.random.default_rng(0).choice(np.unique(g), a.patients, replace=False)
        rows = rows[np.isin(g, keep)]
    fit, val = inner_split(g[rows], a.val_frac, a.seed * 100)
    fit, val = rows[fit], rows[val]
    X = torch.from_numpy(d["X_train"]).float()
    yc = torch.from_numpy(d["y_class_train"]).float()
    lv = torch.from_numpy(lv_tr_all.astype(np.int64))
    X_te = torch.from_numpy(d["X_test"]).float()
    yc_te = d["y_class_test"].astype(np.float32)
    yc_val, lv_val = d["y_class_train"][val].astype(np.float32), lv_tr_all[val]
    X_val = X[torch.as_tensor(val)]

    prior = None
    if not a.no_level_prior:
        pos = {f: i for i, f in enumerate(names)}
        idx_rx = [pos.get(f"prior_rx_{dr}", -1) for dr in drugs]
        idx_dose = [pos.get(f"prior_dose_{dr}", -1) for dr in drugs]
        prior = (idx_rx, idx_dose, prior_values(d["X_train"][fit], idx_dose, a.prior_values))
        if a.note_prior:
            n_rx = [pos.get(f"note_rx_{dr}", -1) for dr in drugs]
            n_dose = [pos.get(f"note_dose_{dr}", -1) for dr in drugs]
            print(f"--note-prior: признак note_dose_X найден у {sum(j >= 0 for j in n_dose)} препаратов")
            prior = (prior, (n_rx, n_dose, prior_values(d["X_train"][fit], n_dose, a.prior_values)))
    set_seed(a.seed)
    model = DrugMoELevels(X.shape[1], a.hidden, len(drugs), C, a.num_experts, a.dropout, prior,
                          class_skip=not a.no_class_skip, history=hist).to(device)
    if prior is not None and not a.no_prior_init:
        fit_idx = torch.as_tensor(fit)
        (init_level_prior_pair if a.note_prior else init_level_prior)(model, X[fit_idx], lv[fit_idx])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps = a.epochs * math.ceil(len(fit) / a.batch_size)
    sched = make_scheduler(opt, "cosine", steps)
    print(f"Данные: {len(fit)} fit / {len(val)} val / {X_te.shape[0]} test, {X.shape[1]} признаков, {len(drugs)} препаратов, "
          f"{C} классов уровня | в метрике дозы {int(in_metric.sum())} препаратов | seed {a.seed}")
    print(f"hidden={a.hidden} experts={a.num_experts} dropout={a.dropout} lr={a.lr} wd={a.weight_decay} bs={a.batch_size} "
          f"epochs={a.epochs} lambda_level={a.lambda_level} class_skip={not a.no_class_skip} level_prior={prior is not None} prior_init={prior is not None and not a.no_prior_init}")

    best = None
    fit_t = torch.as_tensor(fit)
    t0 = time.time()
    for ep in range(a.epochs):
        lam = a.lambda_level * ep / max(a.epochs - 1, 1)
        model.train()
        perm = fit_t[torch.randperm(len(fit_t))]
        tot_c = tot_l = 0.0
        for i in range(0, len(perm), a.batch_size):
            idx = perm[i:i + a.batch_size]
            if len(idx) < 2:
                continue
            lc, ll = model(X[idx])
            loss_c = F.binary_cross_entropy_with_logits(lc, yc[idx])
            tgt = lv[idx]
            has = tgt >= 0
            loss_l = F.cross_entropy(ll[has], tgt[has]) if has.any() else lc.sum() * 0
            opt.zero_grad()
            (loss_c + lam * loss_l).backward()
            opt.step()
            sched.step()
            tot_c += loss_c.item()
            tot_l += loss_l.item()
        nb = math.ceil(len(perm) / a.batch_size)
        Pv, Lv = predict(model, X_val, device)
        Pt, Lt = predict(model, X_te, device)
        auc, acc = per_drug_auc(yc_val, Pv), per_drug_acc(lv_val, Lv)
        if best is None:
            best = dict(P_val=Pv.copy(), P_te=Pt.copy(), L_te=Lt.copy(), auc=np.nan_to_num(auc, nan=-np.inf),
                        acc=np.nan_to_num(acc, nan=-np.inf), ep_auc=np.ones(len(drugs), int),
                        ep_acc=np.ones(len(drugs), int))
        else:
            up_c = np.isnan(auc) | (auc > best["auc"])
            up_l = np.isnan(acc) | (acc > best["acc"])
            best["P_val"][:, up_c], best["P_te"][:, up_c] = Pv[:, up_c], Pt[:, up_c]
            best["L_te"][:, up_l] = Lt[:, up_l]
            best["auc"] = np.where(up_c & ~np.isnan(auc), auc, best["auc"])
            best["acc"] = np.where(up_l & ~np.isnan(acc), acc, best["acc"])
            best["ep_auc"][up_c] = ep + 1
            best["ep_acc"][up_l] = ep + 1
        print(f"  epoch {ep + 1:02d}/{a.epochs} | loss назначения={tot_c / nb:.4f} уровня={tot_l / nb:.4f} lambda={lam:.3f} | "
              f"val auc={np.nanmean(auc):.4f} acc уровня={np.nanmean(acc[in_metric]):.4f} | {time.time() - t0:.0f}s")

    thr = tune_thresholds(yc_val, best["P_val"])
    P, L = best["P_te"], best["L_te"]
    _, _, f1_t = prf_macro(yc_te, (P > thr[None, :]).astype(np.float32))
    auc_te = per_drug_auc(yc_te, P)
    lm, per = level_metrics(lv_te, L, in_metric, C)
    m = dict(model="nn_levels", auc=float(np.nanmean(auc_te)), f1_t=f1_t, **lm)
    pd.DataFrame([m]).set_index("model").to_csv(f"{a.out}/test_metrics.csv")
    per.insert(0, "drug", drugs)
    per["auc"] = auc_te
    per["best_epoch_auc"], per["best_epoch_level"] = best["ep_auc"], best["ep_acc"]
    per.to_csv(f"{a.out}/per_drug.csv", index=False)
    np.savez_compressed(f"{a.out}/test_preds_levels.npz", P=P.astype(np.float16), L=L, thr=thr)
    print("\nМетрики на test:")
    print(pd.Series(m).to_string())
    print(f"лучшая эпоха по препаратам: назначение — медиана {int(np.median(best['ep_auc']))}, "
          f"уровень — медиана {int(np.median(best['ep_acc'][in_metric]))}")


if __name__ == "__main__":
    main()
