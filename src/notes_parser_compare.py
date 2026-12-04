"""
Сравнение разбора списка выписки: версия 1 (подстрока drug_key) и версия 2 (NoteMatcher) на случайной доле эпикризов.
Печатает только агрегаты (число совпадений по препаратам), без текста эпикризов — данные MIMIC остаются локально.

    PYTHONPATH=src python src/notes_parser_compare.py --data data/ds8_adm24_300.npz --frac 0.05
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

import build_dataset as bd
from add_text_features import NOTE_GLOB, _DOSE, _UNIT_MAP, NoteMatcher, parse_med_section


def v1(sec, keys, units):
    out = {}
    lines = [l for l in sec.split("\n") if l.strip()]
    for k, key in enumerate(keys):
        for l in lines:
            if key in l:
                dose = None
                for mm in _DOSE.finditer(l):
                    if _UNIT_MAP.get(mm.group(2).lower(), mm.group(2).lower()) == units[k]:
                        dose = float(mm.group(1))
                        break
                out[k] = dose
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--frac", type=float, default=0.05)
    ap.add_argument("--out", default="results/notes_validation/parser_v1_v2.csv")
    a = ap.parse_args()
    z = np.load(a.data)
    meta = json.loads(str(z["meta_json"]))
    drugs = meta["top_drugs"]
    nm = NoteMatcher(drugs, meta["dominant_unit"])
    keys = [bd.drug_key(dr) for dr in drugs]
    units1 = [_UNIT_MAP.get(u, u) for u in [(meta["dominant_unit"].get(dr) or "?|").split("|")[0].strip().lower()
                                           for dr in drugs]]
    need = set(z["hadm_all"].tolist())
    rng = np.random.default_rng(0)
    K = len(drugs)
    c = {n: np.zeros(K, int) for n in ("v1", "v2", "both", "v1_dose", "v2_dose", "dose_same")}
    n_notes = 0
    for ch in pd.read_csv(sorted(glob.glob(os.path.expanduser(NOTE_GLOB)))[0], usecols=["hadm_id", "text"],
                          dtype={"text": str}, chunksize=20000, encoding_errors="replace"):
        ch = ch[ch["hadm_id"].isin(need)]
        ch = ch[rng.random(len(ch)) < a.frac]
        for t in ch["text"]:
            sec = parse_med_section(t)
            if sec is None:
                continue
            n_notes += 1
            m1, m2 = v1(sec, keys, units1), {k: v for k, (_, v) in nm.match(sec).items()}
            for k in m1:
                c["v1"][k] += 1
                c["v1_dose"][k] += m1[k] is not None
            for k in m2:
                c["v2"][k] += 1
                c["v2_dose"][k] += m2[k] is not None
                if k in m1:
                    c["both"][k] += 1
                    c["dose_same"][k] += m1[k] == m2[k]
        print(f"  эпикризов: {n_notes}", end="\r", flush=True)
    print()
    df = pd.DataFrame(c, index=drugs)
    df["only_v1"], df["only_v2"] = df["v1"] - df["both"], df["v2"] - df["both"]
    df["excluded_v2"] = [dr in nm.drugs and all(k not in mem for _, mem, *_ in nm.groups for k in [i])
                         for i, dr in enumerate(drugs)]
    df.to_csv(a.out)
    tot = df.sum(numeric_only=True)
    print(f"эпикризов {n_notes}: совпадений v1 {tot.v1}, v2 {tot.v2}, общих {tot.both}; только v1 {tot.only_v1} "
          f"({tot.only_v1 / tot.v1:.1%}), только v2 {tot.only_v2}; доза: v1 {tot.v1_dose}, v2 {tot.v2_dose}; "
          f"в общих парах доза совпала в {tot.dose_same / max(tot.both, 1):.1%}")
    pd.set_option("display.width", 200)
    print("\nбольше всего потеряно (только v1):")
    print(df.sort_values("only_v1", ascending=False).head(25)[["v1", "v2", "only_v1", "only_v2", "excluded_v2"]])
    print("\nбольше всего добавлено (только v2):")
    print(df.sort_values("only_v2", ascending=False).head(15)[["v1", "v2", "only_v1", "only_v2"]])


if __name__ == "__main__":
    main()
