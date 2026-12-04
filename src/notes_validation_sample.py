"""
Выборка выписных эпикризов для ручной проверки разбора раздела «Discharge Medications» (add_text_features.py).

    python src/notes_validation_sample.py --data data/ds8_adm24_300.npz --n 150 --out results/notes_validation
    python src/notes_validation_sample.py --score results/notes_validation        # после разметки

Создаёт (данные MIMIC — только локально, не публиковать, не отправлять во внешние сервисы):
  notes.csv    по эпикризу: note_id, hadm_id, текст раздела лекарств; столбец для разметки missed_drugs —
               целевые препараты из списка ниже, которые ЕСТЬ в разделе, но разбор их не нашёл (через «;»);
  matches.csv  по найденной паре (эпикриз, препарат): строка раздела, распознанная доза и единица;
               разметка: match_ok (1 — препарат в строке действительно этот целевой препарат, 0 — нет),
                         dose_ok (1 — доза верна, 0 — неверна, пусто — доза не распознана);
               missed_dose: 1, если доза в строке была, но не распознана (иначе пусто);
  targets.txt  300 целевых препаратов и ключ поиска (как сопоставляется с текстом).
--score считает точность сопоставления препаратов, полноту (по missed_drugs), точность и полноту доз.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

import build_dataset as bd
from add_text_features import NOTE_GLOB, PARSER_VERSION, _UNIT_MAP, NoteMatcher, parse_med_section
import json


def sample(a):
    z = np.load(a.data)                      # только meta и hadm_all, без матриц признаков
    meta = json.loads(str(z["meta_json"]))
    d = dict(hadm_all=z["hadm_all"])
    drugs = meta["top_drugs"]
    nm = NoteMatcher(drugs, meta["dominant_unit"])
    units = nm.units
    keys = {k: rx.pattern for rx, mem, *_ in nm.groups for k in mem}
    path = sorted(glob.glob(os.path.expanduser(NOTE_GLOB)))[0]
    need = set(d["hadm_all"].tolist())
    rng = np.random.default_rng(a.seed)
    # кандидаты: эпикризы госпитализаций когорты; берём случайные note_id по хэшу, пока не наберём n с разделом
    rows = []
    for ch in pd.read_csv(path, usecols=["note_id", "hadm_id", "text"], dtype={"text": str}, chunksize=20000,
                          encoding_errors="replace"):
        ch = ch[ch["hadm_id"].isin(need)]
        ch = ch[rng.random(len(ch)) < a.frac]
        for nid, h, t in zip(ch["note_id"], ch["hadm_id"], ch["text"]):
            sec = parse_med_section(t)
            if sec is not None:
                rows.append((nid, int(h), sec))
        print(f"  кандидатов: {len(rows)}", end="\r", flush=True)
    print()
    idx = rng.choice(len(rows), size=min(a.n, len(rows)), replace=False)
    notes, matches = [], []
    for i in sorted(idx):
        nid, h, sec = rows[i]
        for k, (line, v) in sorted(nm.match(sec).items()):
            dose = "" if v is None else f"{v:g}"
            matches.append(dict(note_id=nid, drug=drugs[k], key=keys[k], line=line, parsed_dose=dose,
                                unit=units[k] if dose else "", expected_unit=units[k], match_ok="", dose_ok="",
                                missed_dose=""))
        notes.append(dict(note_id=nid, hadm_id=h, n_matches=sum(m["note_id"] == nid for m in matches),
                          missed_drugs="", med_section=sec.strip()))
    os.makedirs(a.out, exist_ok=True)
    pd.DataFrame(notes).to_csv(f"{a.out}/notes.csv", index=False)
    mt = pd.DataFrame(matches)
    mt.insert(0, "order", rng.permutation(len(mt)) + 1)             # перемешано: размечать по порядку order
    mt.sort_values("order").to_csv(f"{a.out}/matches.csv", index=False)
    with open(f"{a.out}/targets.txt", "w") as f:
        for k, (dr, u) in enumerate(zip(drugs, units)):
            f.write(f"{dr}\tключ: {keys.get(k, '(не ищется в выписке)')}\tединица: {u}\n")
    m = pd.DataFrame(matches)
    print(f"разбор версии {PARSER_VERSION} | эпикризов {len(notes)}, найденных пар {len(m)}, с дозой {(m['parsed_dose'] != '').sum()} -> {a.out}")


def score(out):
    m = pd.read_csv(f"{out}/matches.csv")
    n = pd.read_csv(f"{out}/notes.csv")
    mo = m[m["match_ok"].notna()]
    tp = int((mo["match_ok"] == 1).sum())
    fp = int((mo["match_ok"] == 0).sum())
    missed = int(n["missed_drugs"].fillna("").map(lambda s: len([x for x in str(s).split(";") if x.strip()])).sum())
    print(f"сопоставление препаратов: размечено пар {len(mo)}; точность {tp / max(tp + fp, 1):.3f} "
          f"({tp}/{tp + fp}); полнота {tp / max(tp + missed, 1):.3f} (пропущено {missed})")
    good = mo[mo["match_ok"] == 1]
    parsed = good[good["parsed_dose"].notna()]
    dok = parsed["dose_ok"]
    print(f"дозы: распознано {len(parsed)}/{len(good)}; точность {(dok == 1).sum() / max(dok.notna().sum(), 1):.3f}; "
          f"не распознаны, хотя были: {int((good['missed_dose'] == 1).sum())}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--frac", type=float, default=0.01, help="доля эпикризов в пуле кандидатов (для скорости)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/notes_validation")
    ap.add_argument("--score")
    a = ap.parse_args()
    if a.score:
        score(a.score)
    else:
        sample(a)


if __name__ == "__main__":
    main()
