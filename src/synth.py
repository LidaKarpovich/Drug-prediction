"""
Синтетическая проверка гипотезы: совместная MoE-сеть обгоняет отдельные модели на препарат (XGBoost),
когда у препаратов общая скрытая структура, а положительных примеров на препарат мало.

Генератор продолжает generate_dataset из «Lab project 3.ipynb»:
  X как в ноутбуке: x1 in {1..4} (группа), остальные признаки ~ U(0.1 * группа, 0.5).
  structure=notebook — формулы ноутбука (dependency=linear): logits = X @ A, softmax, назначен, если p > 1/K;
                       доза = softplus(X @ W + p * beta + bias + шум). Все препараты частые (~43%).
  structure=shared   — r скрытых «состояний» (как диагнозы): h_j = tanh(взвешенная сумма 5 случайных признаков).
                       Назначение препарата k зависит от 3 из r общих состояний, доза — от 2 других общих
                       состояний и от вероятности назначения (p * beta, как в ноутбуке).
                       Частоты препаратов — длинный хвост: от p_max до p_min (геометрически).
  structure=indep    — контроль: то же, но у каждого препарата СВОИ состояния (общей структуры нет).
Гипотеза предсказывает: на shared сеть выигрывает у XGBoost на редких препаратах, на indep — нет.

Команды (из корня проекта):
  python src/synth.py gen --structure shared --seed 1          # -> data/synth/shared_s1.npz
  python src/synth.py nn  --structure shared --seed 1 --n-train 20000
  python src/synth.py xgb --structure shared --seed 1 --n-train 20000   # отдельный процесс (без torch)
  python src/synth.py report
Готовая серия: results/synth_tail/run.sh. Предсказания на test: results/synth_tail/preds/*.npz.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import line_buffered_output, load_dataset, save_dataset, tune_thresholds  # noqa: E402

line_buffered_output()
DATA_DIR = "data/synth"
OUT_DIR = "results/synth_tail"
N_TEST = 20000
N_MAX_TRAIN = 80000
BUCKETS = [("частые (>=5%)", 0.05, 1.01), ("средние (1-5%)", 0.01, 0.05), ("редкие (<1%)", 0.0, 0.01)]


# ============================================================
# ГЕНЕРАТОР
# ============================================================
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def softplus(z):
    return np.logaddexp(0.0, z)


def std(a):
    return (a - a.mean(0)) / (a.std(0) + 1e-9)


def calibrate_bias(z, p):
    """Сдвиг b, при котором средняя sigmoid(z + b) = p (бисекция)."""
    lo, hi = -30.0, 30.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if sigmoid(z + mid).mean() < p else (lo, mid)
    return (lo + hi) / 2


def generate_notebook(n, seed, n_features=100, n_classes=10):
    """generate_dataset(dependency='linear') из «Lab project 3.ipynb» дословно (torch-генераторы, A с seed 22)."""
    import torch
    import torch.nn.functional as F
    gen_A = torch.Generator().manual_seed(22)
    A = torch.empty(n_features, n_classes).uniform_(0, 1, generator=gen_A)
    gen = torch.Generator().manual_seed(seed)
    x1 = torch.randint(1, 5, (n,), generator=gen)
    X_rest = torch.zeros(n, n_features - 1)
    for g in [1, 2, 3, 4]:
        mask = (x1 == g)
        X_rest[mask] = torch.empty(int(mask.sum()), n_features - 1).uniform_(g * 0.1, 0.5, generator=gen)
    X = torch.cat([x1.float().unsqueeze(1), X_rest], dim=1)
    logits = X @ A + torch.randn(n, n_classes, generator=gen) * 0.01
    proba = torch.softmax(logits, dim=1)
    y = (proba > 1.0 / n_classes).float()
    W = torch.empty(n_features, n_classes).uniform_(-1, 1, generator=gen)
    beta = torch.empty(n_classes).uniform_(0.5, 2.0, generator=gen)
    bias = torch.empty(n_classes).uniform_(0.1, 0.5, generator=gen)
    noise = torch.randn(n, n_classes, generator=gen) * 0.05
    dose = F.softplus(X @ W + proba * beta + bias + noise)
    y = y.numpy()
    return X.numpy(), y, (dose.numpy() * y).astype(np.float32), dict(prevalence=y.mean(0).tolist())


def generate(structure, n, seed, K=100, n_features=100, r=8, p_max=0.3, p_min=0.003, signal=2.5, dose_noise=0.3):
    if structure == "notebook":
        return generate_notebook(n, seed, n_features)
    rs = np.random.default_rng(10_000 + seed)     # «мир»: матрицы и состояния (как seed 22 для A в ноутбуке)
    rng = np.random.default_rng(seed)             # пациенты, метки, шум
    x1 = rng.integers(1, 5, n)
    low = 0.1 * x1
    Xr = low[:, None] + (0.5 - low)[:, None] * rng.random((n, n_features - 1))
    X = np.column_stack([x1, Xr]).astype(np.float32)
    Xs = std(X)

    def new_state():
        idx = rs.choice(n_features, 5, replace=False)
        w = rs.normal(size=5) * 2 / np.sqrt(5)
        return np.tanh(Xs[:, idx] @ w)

    shared = np.column_stack([new_state() for _ in range(r)]) if structure == "shared" else None
    prev = np.geomspace(p_max, p_min, K)
    y = np.zeros((n, K), np.float32)
    dose = np.zeros((n, K), np.float32)
    beta, bias = rs.uniform(0.5, 2, K), rs.uniform(0.1, 0.5, K)
    for k in range(K):
        if structure == "shared":
            j = rs.choice(r, 5, replace=False)
            Hc, Hd = shared[:, j[:3]], shared[:, j[3:]]
        elif structure == "indep":
            Hc = np.column_stack([new_state() for _ in range(3)])
            Hd = np.column_stack([new_state() for _ in range(2)])
        else:
            raise ValueError(structure)
        z = std(Hc @ rs.normal(size=3)) * signal
        z = z + calibrate_bias(z, prev[k])
        p = sigmoid(z)
        y[:, k] = rng.random(n) < p
        d_lin = std(Hd @ rs.normal(size=2))
        dose[:, k] = softplus(1.0 + 0.8 * d_lin + beta[k] * p + bias[k] + dose_noise * rng.normal(size=n))
    return X, y, dose * y, dict(prevalence=prev.tolist())


def data_path(structure, seed):
    return f"{DATA_DIR}/{structure}_s{seed}.npz"


def cmd_gen(a):
    os.makedirs(DATA_DIR, exist_ok=True)
    X, y, yr, info = generate(a.structure, N_MAX_TRAIN + N_TEST, a.seed, K=10 if a.structure == "notebook" else 100)
    K = y.shape[1]
    drugs = [f"d{k:03d}" for k in range(K)]
    tr, te = slice(0, N_MAX_TRAIN), slice(N_MAX_TRAIN, None)
    cv = [float(yr[y[:, k] == 1, k].std() / yr[y[:, k] == 1, k].mean()) for k in range(K)]
    meta = dict(source=f"synth {a.structure} seed {a.seed}", top_drugs=drugs, n_features=X.shape[1], n_classes=K,
                feature_names=["x1"] + [f"x{i}" for i in range(2, X.shape[1] + 1)],
                dose_info={d: {"cv": c} for d, c in zip(drugs, cv)}, **info)
    g = np.arange(len(X))
    save_dataset(data_path(a.structure, a.seed), dict(
        X_train=X[tr], y_class_train=y[tr], y_reg_train=yr[tr], groups_train=g[tr],
        X_test=X[te], y_class_test=y[te], y_reg_test=yr[te], groups_test=g[te]), meta)
    f = y[tr].mean(0)
    print(f"{data_path(a.structure, a.seed)}: train {N_MAX_TRAIN}, test {N_TEST}, {K} препаратов, "
          f"назначений на пациента {y.sum(1).mean():.2f}, частота препаратов {f.min():.4f}..{f.max():.3f}")


def load_split(a):
    d = load_dataset(data_path(a.structure, a.seed))
    n = a.n_train
    return (d["X_train"][:n].astype(np.float32), d["y_class_train"][:n].astype(np.float32),
            d["y_reg_train"][:n].astype(np.float32), d["X_test"].astype(np.float32), d["meta"])


def pred_path(model, a):
    return f"{OUT_DIR}/preds/{model}_{a.structure}_s{a.seed}_n{a.n_train}.npz"


# ============================================================
# МОДЕЛИ (те же функции, что на MIMIC)
# ============================================================
def cmd_nn(a):
    import torch
    import train_nn
    X, yc, yr, X_te, meta = load_split(a)
    K = yc.shape[1]
    sys.argv = ["train_nn.py", "--arch", "wide", "--normalize-doses", "--strategies", a.strategy,
                "--batch-size", str(a.batch_size), "--num-experts", "4", "--epoch-scale", "2", "--out", f"{OUT_DIR}/tmp"]
    args = train_nn.parse_args()
    # R2 в критерии ранней остановки — только по препаратам, у которых во внутреннем val >= 20 назначений:
    # на 1–2 назначениях R2 скачет на сотни единиц и делает критерий шумом (на MIMIC такого нет: топ-50 частые)
    args.reg_mask, args.ref_idx = yc.mean(0) * len(yc) * args.val_frac >= 20, None
    mu, sd = X.mean(0), X.std(0) + 1e-6           # в MIMIC признаки стандартизует build_dataset
    X, X_te = (X - mu) / sd, (X_te - mu) / sd
    t0 = time.time()
    Xt, yct, yrt = (torch.from_numpy(v) for v in (X, yc, yr))
    model, stats, thr, _, used = train_nn.fit_eval_model(
        Xt, yct, yrt, yct.clone(), np.arange(len(X)), a.seed, a.seed * 100, train_nn.STRATEGIES[a.strategy], args,
        X.shape[1], K, torch.device("cpu"))
    P, _, R = train_nn.predict(model, torch.from_numpy(X_te), torch.device("cpu"), stats)
    save_preds("nn", a, P, R, thr, time.time() - t0, used)


def cmd_xgb(a):
    from types import SimpleNamespace

    from common import inner_split
    from train_xgb import xgb_fit_predict
    X, yc, yr, X_te, meta = load_split(a)
    xa = SimpleNamespace(n_estimators=2000, es_rounds=50, max_depth=6, min_child_weight=5.0, lr=0.05, jobs=-1)
    fit, val = inner_split(np.arange(len(X)), 0.1, a.seed * 100)
    t0 = time.time()
    P, _, R, thr = xgb_fit_predict(X[fit], yc[fit], yr[fit], yc[fit], X[val], yc[val], yr[val], yc[val], X_te,
                                   a.seed, xa)
    save_preds("xgb", a, P, R, thr, time.time() - t0, None)


def save_preds(model, a, P, R, thr, sec, used):
    os.makedirs(f"{OUT_DIR}/preds", exist_ok=True)
    np.savez_compressed(pred_path(model, a), P=P.astype(np.float32), R=R.astype(np.float32), thr=thr,
                        seconds=sec)
    print(f"{model} {a.structure} seed {a.seed} n_train {a.n_train}: {sec:.0f} с"
          + (f", эпохи {used}" if used else "") + f" -> {pred_path(model, a)}")


# ============================================================
# ОТЧЁТ: метрики по группам частоты препарата
# ============================================================
def per_drug(P, R, thr, y, yr):
    from sklearn.metrics import roc_auc_score
    rows = []
    for k in range(y.shape[1]):
        pos = y[:, k] == 1
        pred = P[:, k] > thr[k]
        tp = (pred & pos).sum()
        f1 = 2 * tp / max(pred.sum() + pos.sum(), 1)
        auc = roc_auc_score(pos, P[:, k]) if 0 < pos.sum() < len(pos) else np.nan
        r2 = np.nan
        if pos.sum() >= 20:
            t, p = yr[pos, k], R[pos, k]
            r2 = 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()
        rows.append(dict(auc=auc, f1_t=f1, r2=r2))
    return pd.DataFrame(rows)


def cmd_report(a):
    rows = []
    for f in sorted(glob.glob(f"{OUT_DIR}/preds/nn_*.npz")):
        tag = os.path.basename(f)[3:-4]                       # shared_s1_n20000
        fx = f"{OUT_DIR}/preds/xgb_{tag}.npz"
        if not os.path.exists(fx):
            continue
        structure, s, n = tag.split("_")
        d = load_dataset(data_path(structure, int(s[1:])))
        y, yr = d["y_class_test"], d["y_reg_test"]
        freq = d["y_class_train"].mean(0)
        res = {}
        for model, path in (("nn", f), ("xgb", fx)):
            z = np.load(path)
            res[model] = per_drug(z["P"], z["R"], z["thr"], y, yr)
        for name, lo, hi in BUCKETS + [("все", 0.0, 1.01)]:
            m = (freq >= lo) & (freq < hi)
            if not m.any():
                continue
            row = dict(structure=structure, seed=int(s[1:]), n_train=int(n[1:]), bucket=name, n_drugs=int(m.sum()))
            for model in ("nn", "xgb"):
                for met in ("auc", "f1_t", "r2"):
                    row[f"{met}_{model}"] = res[model].loc[m, met].mean()
            row["nn_wins_auc"] = int((res["nn"].loc[m, "auc"] > res["xgb"].loc[m, "auc"]).sum())
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        print("нет пар nn/xgb")
        return
    for met in ("auc", "f1_t", "r2"):
        df[f"d_{met}"] = df[f"{met}_nn"] - df[f"{met}_xgb"]
    df.to_csv(f"{OUT_DIR}/summary.csv", index=False)
    agg = df.groupby(["structure", "n_train", "bucket"], sort=False).mean(numeric_only=True).drop(columns="seed")
    pd.set_option("display.width", 250)
    print(agg.round(3).to_string())
    print(f"\n-> {OUT_DIR}/summary.csv (d_* = NN − XGBoost, > 0 — сеть лучше)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "nn", "xgb", "report"])
    ap.add_argument("--structure", choices=["notebook", "shared", "indep"], default="shared")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--strategy", default="joint_curriculum")
    ap.add_argument("--batch-size", type=int, default=256)
    a = ap.parse_args()
    {"gen": cmd_gen, "nn": cmd_nn, "xgb": cmd_xgb, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
