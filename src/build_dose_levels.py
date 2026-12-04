"""
Метка «уровень дозы» для готового датасета (без пересборки признаков): доза как выбор из стандартных
назначений препарата, а не число.

    python src/build_dose_levels.py --data data/ds6_adm24_300.npz --out data/ds6_dose_levels.npz

Для каждой пары (госпитализация, препарат), назначенной в окне метки:
  * берутся назначения в основной паре «единица|путь» препарата (как в датасете);
  * уровень = запись дозы первого по времени назначения как есть: число («650») или диапазон («5-10»,
    диапазоны не усредняются);
  * если в первый момент времени сразу несколько назначений с РАЗНЫМИ дозами (протокольные наборы: калий,
    магний; титруемые инфузии) — метка неоднозначна, пара исключается (-1).
Классы препарата: N_TOP самых частых уровней на train (0..N_TOP-1) и «другая» (N_TOP). -1 = вне задачи дозы.

Препарат входит в метрику дозы (in_metric), если: доля неоднозначных пар <= MAX_AMBIG, самая частая доза
покрывает <= MAX_MODE назначений на train и наблюдений на train >= MIN_OBS.
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd

import build_dataset as bd
from common import load_dataset

N_TOP, MAX_AMBIG, MAX_MODE, MIN_OBS = 3, 0.15, 0.90, 200
_NUM = re.compile(r"^\s*([\d.]+)\s*$")
_RANGE = re.compile(r"^\s*([\d.]+)\s*-\s*([\d.]+)\s*$")


def dose_token(s):
    """'5.0' -> '5'; '5 - 10' -> '5-10'; ноль, пусто и прочее -> None."""
    if s is None or s != s:
        return None
    m = _NUM.match(str(s))
    try:
        if m:
            v = float(m.group(1))
            return f"{v:g}" if v > 0 else None
        m = _RANGE.match(str(s))
        if m:
            lo, hi = float(m.group(1)), float(m.group(2))
            return f"{lo:g}-{hi:g}" if hi > 0 else None
    except ValueError:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=None, help="pkl с назначениями (по умолчанию ищется в ~/mimic_cache)")
    a = ap.parse_args()

    d = load_dataset(a.data)
    meta = d["meta"]
    drugs = meta["top_drugs"]
    K = len(drugs)
    label_hi = meta["label_hi_hours"]
    cache = a.cache
    if cache is None:
        cands = [f for f in os.listdir(bd.CACHE_DIR) if f.startswith(f"presc_v4_top{K}_")]
        cache = os.path.join(bd.CACHE_DIR, sorted(cands)[-1])
    print(f"[cache] {cache}", flush=True)
    top, presc, _ = pd.read_pickle(cache)
    assert list(top) == list(drugs), "кэш назначений не соответствует датасету"

    adm = pd.read_csv(bd.path_of("admissions"), usecols=["hadm_id", "admittime"], dtype={"admittime": str})
    adm = adm.drop_duplicates("hadm_id")
    admit = pd.Series(bd.to_seconds(adm["admittime"]), index=adm["hadm_id"].values)
    presc["t"] = bd.to_seconds(presc["starttime"])
    presc["h"] = (presc["t"] - presc["hadm_id"].map(admit)) / 3600.0
    if label_hi is not None:
        presc = presc[presc["h"] <= label_hi].copy()
    if meta.get("pre_admit"):                       # датасет с --pre-admit: метка — только назначения после admittime
        presc = presc[presc["h"] >= 0].copy()
    print(f"назначений в окне метки: {len(presc)}", flush=True)

    presc["route_g"] = bd.route_group(presc["route"].astype(object))
    presc["ur"] = presc["dose_unit_rx"].astype(object).fillna("?").astype(str) + "|" + presc["route_g"].astype(str)
    uniq = presc["dose_val_rx"].astype(object).dropna().unique()
    tok_map = {u: dose_token(u) for u in uniq}
    presc["tok"] = presc["dose_val_rx"].astype(object).map(tok_map)
    ok = presc["tok"].notna() & (presc["ur"] == presc["drug_norm"].map(meta["dominant_unit"]))
    v = presc[ok]
    print(f"из них с дозой в основной единице и пути: {ok.mean():.3f}; диапазонов: "
          f"{v['tok'].str.contains('-').mean():.3f}", flush=True)

    key = ["hadm_id", "drug_norm"]
    first = v[v["t"] == v.groupby(key)["t"].transform("min")]
    agg = first.groupby(key)["tok"].agg(tok="first", nu="nunique").reset_index()
    agg["ambig"] = agg["nu"] > 1
    print(f"пар (госпитализация, препарат) с дозой: {len(agg)}; неоднозначных: {agg['ambig'].mean():.3f}", flush=True)

    col = {dr: k for k, dr in enumerate(drugs)}
    out, info = {}, {}
    row_tr = pd.Series(np.arange(len(d["hadm_train"])), index=d["hadm_train"])
    row_te = pd.Series(np.arange(len(d["hadm_test"])), index=d["hadm_test"])
    agg["k"] = agg["drug_norm"].map(col)
    agg["r_tr"] = agg["hadm_id"].map(row_tr)
    agg["r_te"] = agg["hadm_id"].map(row_te)
    lvl = {"train": np.full((len(row_tr), K), -1, np.int8), "test": np.full((len(row_te), K), -1, np.int8)}
    for dr, x in agg.groupby("drug_norm"):
        k = col[dr]
        tr = x[x["r_tr"].notna()]
        clean = tr[~tr["ambig"]]
        vc = clean["tok"].value_counts()
        levels = list(vc.index[:N_TOP])
        cls = {t: i for i, t in enumerate(levels)}
        for split, rc in (("train", "r_tr"), ("test", "r_te")):
            s = x[x[rc].notna() & ~x["ambig"]]
            lvl[split][s[rc].astype(int).values, k] = s["tok"].map(cls).fillna(N_TOP).astype(np.int8).values
        n = len(clean)
        mode = float(vc.iloc[0] / n) if n else float("nan")
        amb = float(tr["ambig"].mean()) if len(tr) else float("nan")
        info[dr] = dict(levels=levels, shares=[round(float(c / n), 4) for c in vc.iloc[:N_TOP]] if n else [],
                        n_levels=int(len(vc)), n_train=int(n), mode_share=mode, ambig_share=amb,
                        unit_route=meta["dominant_unit"].get(dr),
                        in_metric=bool(n >= MIN_OBS and amb <= MAX_AMBIG and mode <= MAX_MODE))
    for dr in drugs:
        info.setdefault(dr, dict(levels=[], shares=[], n_levels=0, n_train=0, mode_share=float("nan"),
                                 ambig_share=float("nan"), unit_route=None, in_metric=False))

    # согласованность с меткой назначения датасета
    for split in ("train", "test"):
        y = d[f"y_class_{split}"]
        has = lvl[split] >= 0
        print(f"[{split}] пар с уровнем дозы: {int(has.sum())}; из них назначены по метке датасета: "
              f"{(y[has] == 1).mean():.4f}; доля назначенных, у которых есть уровень: {has.sum() / y.sum():.3f}")
    df = pd.DataFrame(info).T.loc[drugs]
    inm = df["in_metric"].astype(bool)
    print(f"\nпрепаратов в метрике дозы: {int(inm.sum())}/{K}")
    print(f"  исключены: неоднозначных пар > {MAX_AMBIG}: {int((df.ambig_share.astype(float) > MAX_AMBIG).sum())}; "
          f"самая частая доза > {MAX_MODE}: {int((df.mode_share.astype(float) > MAX_MODE).sum())}; "
          f"наблюдений < {MIN_OBS}: {int((df.n_train.astype(int) < MIN_OBS).sum())}")
    m = df[inm]
    print(f"  в метрике: доля самой частой дозы, медиана {m.mode_share.astype(float).median():.3f}; "
          f"доля класса «другая», медиана {(1 - m.shares.map(sum)).median():.3f}")
    pd.set_option("display.width", 220)
    print(df.head(20)[["levels", "shares", "n_train", "ambig_share", "unit_route", "in_metric"]].to_string())
    np.savez_compressed(a.out, lvl_train=lvl["train"], lvl_test=lvl["test"],
                        meta_json=json.dumps(dict(n_top=N_TOP, drugs=drugs, info=info), ensure_ascii=False))
    df.to_csv(a.out.replace(".npz", "_info.csv"))
    print(f"\n-> {a.out}")


if __name__ == "__main__":
    main()
