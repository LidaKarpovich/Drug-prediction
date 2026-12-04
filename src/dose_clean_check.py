"""
Можно ли «почистить» шум метки дозы? Проверка без переобучения.

    python src/dose_clean_check.py --data data/ds8_adm24_300.npz

Метка дозы датасета = доза первого назначения препарата в окне [0, 24] ч (основная пара «единица|путь»).
Из таблицы pharmacy для каждого назначения берутся признаки, которые делают первую дозу плохо определённой:
  prn      — «по требованию» (frequency содержит PRN);
  sliding  — шкала дозирования (sliding_scale = Y; инсулин, калий);
  range    — доза записана диапазоном («1-2»);
  infusion — инфузия / титрование (infusion_type задан);
  tie      — в первый момент времени несколько назначений с разными дозами (протокольный набор).
Считается:
  1) доля таких пар;
  2) «потолок» — R² второго назначения того же препарата в те же сутки как прогноза первого, на всех парах и
     на чистых; плюс то же для суточной дозы (доза × doses_per_24_hrs);
  3) R² уже обученных моделей на тесте отдельно на чистых и «шумных» парах.
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd

import build_dataset as bd
from common import reg_mask_from_meta

MODELS = {"сеть с историей": "results/ds8_hist/nn_hist_s1/test_preds_nn.npz",
          "сеть без истории": "results/ds8_final/nn_s1/test_preds_nn.npz",
          "XGBoost": "results/ds8_final/xgb_s42/test_preds_xgb.npz"}


def r2(t, p):
    return 1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    z = np.load(a.data)
    meta = json.loads(str(z["meta_json"]))
    drugs = meta["top_drugs"]
    dset = set(drugs)

    # ---------- назначения с pharmacy_id ----------
    cols = ["hadm_id", "pharmacy_id", "drug", "starttime", "dose_val_rx", "dose_unit_rx", "route", "doses_per_24_hrs"]
    parts = []
    for ch in pd.read_csv(bd.path_of("prescriptions"), usecols=cols, chunksize=2_000_000, dtype=str):
        ch = ch.dropna(subset=["hadm_id"])
        ch["drug_norm"] = ch["drug"].str.strip().str.lower().replace(bd.DRUG_ALIASES)
        parts.append(ch[ch["drug_norm"].isin(dset)].drop(columns="drug"))
    p = pd.concat(parts, ignore_index=True)
    p["hadm_id"] = p["hadm_id"].astype("int64")
    adm = pd.read_csv(bd.path_of("admissions"), usecols=["hadm_id", "admittime"], dtype={"admittime": str})
    admit = pd.Series(bd.to_seconds(adm.drop_duplicates("hadm_id")["admittime"]),
                      index=adm.drop_duplicates("hadm_id")["hadm_id"].values)
    p["t"] = bd.to_seconds(p["starttime"])
    p["h"] = (p["t"] - p["hadm_id"].map(admit)) / 3600.0
    p = p[(p["h"] >= 0) & (p["h"] <= meta["label_hi_hours"])].copy()
    p["dose"] = bd.parse_dose(p["dose_val_rx"])
    p["route_g"] = bd.route_group(p["route"])
    p["ur"] = p["dose_unit_rx"].fillna("?").astype(str) + "|" + p["route_g"].astype(str)
    p = p[p["dose"].notna() & (p["dose"] > 0) & (p["ur"] == p["drug_norm"].map(meta["dominant_unit"]))].copy()
    p["range"] = p["dose_val_rx"].str.contains("-", na=False)
    p["n24"] = pd.to_numeric(p["doses_per_24_hrs"], errors="coerce")
    print(f"назначений в окне метки с дозой: {len(p)}", flush=True)

    # ---------- pharmacy ----------
    ids = set(p["pharmacy_id"].dropna())
    ph = []
    try:
        ph_path = bd.path_of("pharmacy").replace(".csv.gz", ".csv")  # распакованная копия (Safari)
        ph_path = ph_path if os.path.exists(ph_path) else bd.path_of("pharmacy")
        for ch in pd.read_csv(ph_path, chunksize=2_000_000, dtype=str, encoding_errors="replace",
                              usecols=["pharmacy_id", "frequency", "sliding_scale", "infusion_type", "proc_type"]):
            ph.append(ch[ch["pharmacy_id"].isin(ids)])
    except Exception as e:  # архив pharmacy.csv.gz повреждён -> флаги prn/sliding/infusion недоступны
        print(f"!! pharmacy не читается ({type(e).__name__}): флаги prn/sliding/infusion = False", flush=True)
        ph = [pd.DataFrame(columns=["pharmacy_id", "frequency", "sliding_scale", "infusion_type", "proc_type"])]
    ph = pd.concat(ph).drop_duplicates("pharmacy_id").set_index("pharmacy_id")
    p = p.join(ph, on="pharmacy_id")
    p["prn"] = p["frequency"].str.contains(r"\bPRN\b", case=False, na=False)
    p["sliding"] = p["sliding_scale"].eq("Y")
    p["infusion"] = p["infusion_type"].notna()
    print(f"найдено в pharmacy: {p['frequency'].notna().mean():.3f}", flush=True)

    # ---------- пары: первое назначение ----------
    p = p.sort_values("t")
    key = ["hadm_id", "drug_norm"]
    g = p.groupby(key, sort=False)
    p["k"] = g.cumcount()
    tmin = g["t"].transform("min")
    tie = p[p["t"] == tmin].groupby(key)["dose"].nunique().gt(1).rename("tie")
    first = p[p["k"] == 0].set_index(key)
    first = first.join(tie)
    flags = ["prn", "sliding", "range", "infusion", "tie"]
    first["noisy"] = first[flags].any(axis=1)
    print("\nдоля пар (госпитализация, препарат), где первая доза плохо определена:")
    for f in flags + ["noisy"]:
        print(f"  {f:9s} {first[f].mean():.3f}")
    byd = first.groupby(level="drug_norm")[flags + ["noisy"]].mean()
    print("\nсамые «шумные» частые препараты:")
    print(byd.reindex(drugs[:60]).sort_values("noisy", ascending=False).head(15).round(2).to_string())

    # ---------- потолок: второе назначение как прогноз первого ----------
    second = p[p["k"] == 1].set_index(key)
    j = first[["dose", "n24", "noisy"]].join(second[["dose", "n24", "prn", "sliding", "range", "infusion"]],
                                             rsuffix="2", how="inner")
    j["noisy2"] = j["noisy"] | j[["prn", "sliding", "range", "infusion"]].any(axis=1)
    j["daily"], j["daily2"] = j["dose"] * j["n24"], j["dose2"] * j["n242"]

    def ceiling(x, c1, c2):
        rows = []
        for dr, s in x.groupby(level="drug_norm"):
            s = s[[c1, c2]].dropna()
            if len(s) < 100:
                continue
            cap = s[c1].quantile(0.99)
            d1, d2 = s[c1].clip(0, cap), s[c2].clip(0, cap)
            if d1.var() > 0:
                rows.append(dict(drug=dr, r2=r2(d1.values, d2.values), same=float((s[c1] == s[c2]).mean())))
        return pd.DataFrame(rows)

    print("\n«потолок»: R² второго назначения в те же сутки как прогноза первого (среднее по препаратам)")
    for name, x, c1, c2 in [("все пары, разовая доза", j, "dose", "dose2"),
                            ("чистые пары, разовая доза", j[~j["noisy2"]], "dose", "dose2"),
                            ("все пары, суточная доза", j, "daily", "daily2"),
                            ("чистые пары, суточная доза", j[~j["noisy2"]], "daily", "daily2")]:
        c = ceiling(x, c1, c2)
        print(f"  {name:28s} препаратов {len(c):3d} | R² {c.r2.mean():.3f} (медиана {c.r2.median():.3f}) | "
              f"доза совпадает {c.same.median():.3f}")

    # ---------- модели на чистых и шумных парах теста ----------
    yr, ok = z["y_reg_test"], z["dose_ok_test"] == 1
    rm, _ = reg_mask_from_meta(meta, 0.1)
    noisy = first["noisy"].unstack().reindex(index=z["hadm_test"], columns=drugs).fillna(False).values.astype(bool)
    print(f"\nтест: доля пар с дозой, помеченных шумными: {noisy[ok].mean():.3f}")
    for name, path in MODELS.items():
        if not os.path.exists(path):
            continue
        R = np.load(path)["R"]
        out = {}
        for sub_name, sub in (("все", ok), ("чистые", ok & ~noisy), ("шумные", ok & noisy)):
            v = [r2(yr[sub[:, k], k], R[sub[:, k], k]) for k in range(len(drugs))
                 if rm[k] and sub[:, k].sum() >= 30 and yr[sub[:, k], k].var() > 0]
            out[sub_name] = f"{np.mean(v):.3f} ({len(v)} преп.)"
        print(f"  {name:18s} R²: " + " | ".join(f"{k} {v}" for k, v in out.items()))
    # одинаковый набор препаратов для честного сравнения «все» vs «чистые»
    R = np.load(MODELS["сеть с историей"])["R"]
    ks = [k for k in range(len(drugs)) if rm[k] and (ok[:, k] & ~noisy[:, k]).sum() >= 30
          and yr[ok[:, k] & ~noisy[:, k], k].var() > 0]
    a_ = np.mean([r2(yr[ok[:, k], k], R[ok[:, k], k]) for k in ks])
    c_ = np.mean([r2(yr[ok[:, k] & ~noisy[:, k], k], R[ok[:, k] & ~noisy[:, k], k]) for k in ks])
    print(f"  сеть с историей на одних и тех же {len(ks)} препаратах: все пары {a_:.3f} -> чистые {c_:.3f}")
    byd.to_csv("results/ds8_hist/dose_noise_flags_by_drug.csv")


if __name__ == "__main__":
    main()
