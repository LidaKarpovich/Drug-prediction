"""Сводка задачи «уровень дозы»: XGBoost против сети (каждый seed и голосование seed'ов) по группам частоты.
    python src/levels_compare.py --dir results/ds6_levels --nn nn2_s42 nn2_s1 nn2_s2 > results/ds6_levels/summary.txt"""
import argparse
import json
import os

import numpy as np
import pandas as pd

from levels_metrics import level_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--levels", default="data/ds6_dose_levels.npz")
    ap.add_argument("--nn", nargs="+", required=True)
    a = ap.parse_args()
    z = np.load(a.levels)
    lm = json.loads(str(z["meta_json"]))
    drugs, lv, C = lm["drugs"], z["lvl_test"], lm["n_top"] + 1
    inm = np.array([lm["info"][d]["in_metric"] for d in drugs])
    preds = {"xgb": np.load(f"{a.dir}/xgb/test_preds_levels.npz")["L"]}
    nn = [n for n in a.nn if os.path.exists(f"{a.dir}/{n}/test_preds_levels.npz")]
    for n in nn:
        preds[n] = np.load(f"{a.dir}/{n}/test_preds_levels.npz")["L"]
    if len(nn) >= 3:
        L = [preds[n] for n in nn[:3]]
        preds["nn_vote"] = np.where(L[1] == L[2], L[1], L[0])
    rows, per = [], {}
    for name, P in preds.items():
        s, p = level_metrics(lv, P, inm, C)
        per[name] = p
        rows.append(dict(model=name, **s))
    print("Итог (среднее по препаратам в метрике дозы):")
    print(pd.DataFrame(rows).set_index("model").round(3).to_string())
    rank = np.arange(1, len(drugs) + 1)
    sel = inm & per["xgb"]["level_acc"].notna().values
    print("\nТочность уровня по группам частоты препарата:")
    out = []
    for lo, hi in [(1, 50), (51, 150), (151, 300), (1, 300)]:
        m = sel & (rank >= lo) & (rank <= hi)
        row = {"ранги": f"{lo}-{hi}", "препаратов": int(m.sum()),
               "самая частая": per["xgb"]["mode_acc"][m].mean()}
        for name in preds:
            row[name] = per[name]["level_acc"][m].mean()
        best_nn = "nn_vote" if "nn_vote" in preds else (nn[0] if nn else None)
        if best_nn:
            d = per[best_nn]["level_acc"][m] - per["xgb"]["level_acc"][m]
            row[f"{best_nn} лучше xgb"] = f"{int((d > 0).sum())}/{int(m.sum())}"
        out.append(row)
    print(pd.DataFrame(out).set_index("ранги").round(3).to_string())


if __name__ == "__main__":
    main()
