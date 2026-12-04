"""Из results/nn_tune/summary.csv: аргументы train_nn.py лучшей конфигурации по одной метрике (auc или r2_macro).
Печатает аргументы или пусто, если она совпадает с лучшей по общему критерию (тогда отдельный прогон не нужен)."""
import json, sys
import pandas as pd
sys.path.insert(0, "src")
from tune_nn import BASE, cfg_args, name_of

metric = sys.argv[1]
s = pd.read_csv("results/nn_tune/summary.csv")
row = s.loc[s[metric].idxmax()]
joint = json.load(open("results/nn_tune/best.json"))["best"]
c = {k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in BASE}
for k in ("experts", "batch"):
    c[k] = int(c[k])
print("" if name_of(c) == name_of(joint) else " ".join(cfg_args(c)))
