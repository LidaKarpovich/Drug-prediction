"""Remove discharge notes unavailable at the current admission from flat and sequential inputs.

No labels are used. Cache timestamps inside the project; leave all original datasets unchanged.
Since existing parser caches do not identify the exact note row, use the latest storetime of ANY
discharge note for the historical admission. This is conservative when there are multiple documents.
"""
import csv
import gzip
import json
from pathlib import Path
import sys

import numpy as np

from common import load_dataset, save_dataset


UNKNOWN = np.iinfo(np.int64).max


def seconds(stamp):
    try:
        value = np.datetime64(stamp, "s")
        return UNKNOWN if np.isnat(value) else int(value.astype(np.int64))
    except (TypeError, ValueError):
        return UNKNOWN


def build_times(cache, admissions, notes):
    cache = Path(cache)
    identity = {str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in (admissions, notes)}
    if cache.exists():
        with np.load(cache) as z:
            if json.loads(str(z["source_json"])) != identity:
                raise ValueError("Timestamp sources changed; choose a new timestamp cache path")
        return
    csv.field_size_limit(sys.maxsize)
    with gzip.open(admissions, "rt", newline="") as f:
        admit = {int(row["hadm_id"]): seconds(row["admittime"]) for row in csv.DictReader(f)}
    latest, unknown = {}, set()
    with gzip.open(notes, "rt", newline="") as f:
        for i, row in enumerate(csv.DictReader(f), 1):
            hadm = int(row["hadm_id"])
            if row["storetime"]:
                latest[hadm] = max(latest.get(hadm, 0), seconds(row["storetime"]))
            else:
                unknown.add(hadm)
            if i % 100000 == 0:
                print(f"timestamp rows: {i}", flush=True)
    ids = np.array(sorted(admit), dtype=np.int64)
    store = np.array([latest.get(int(h), UNKNOWN) if h not in unknown else UNKNOWN for h in ids], np.int64)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, hadm=ids, admit_s=np.array([admit[int(h)] for h in ids], np.int64),
                        note_store_s=store, source_json=np.array(json.dumps(identity)))


def lookup(times, ids, key):
    positions = np.searchsorted(times["hadm"], ids)
    valid = positions < len(times["hadm"])
    clipped = np.minimum(positions, len(times["hadm"]) - 1)
    valid &= times["hadm"][clipped] == ids
    return np.where(valid, times[key][clipped], UNKNOWN)


def restrict_notes(d, times):
    """Update a loaded NN dataset in place, leaving features/targets unrelated to notes unchanged."""
    meta = d["meta"]
    names = meta["feature_names"]
    drugs = {drug: k for k, drug in enumerate(meta["top_drugs"])}
    note_time = lookup(times, d["hadm_all"], "note_store_s")
    table_has = d["hist_note_has"].astype(bool)
    counts = {}
    for split in ("train", "test"):
        X, hi = d[f"X_{split}"], d[f"hist_idx_{split}"]
        current = lookup(times, d[f"hadm_{split}"], "admit_s")
        indices = hi.clip(min=0)
        prior = (hi >= 0) & table_has[indices]
        usable = prior & (note_time[indices] != UNKNOWN) & (current[:, None] != UNKNOWN)
        usable &= note_time[indices] <= current[:, None]
        d[f"hist_note_available_{split}"] = usable.astype(np.uint8)
        has = usable.any(1)
        slot = usable.argmax(1)
        rows = np.flatnonzero(has)
        selected = indices[rows, slot[rows]]
        for j, name in enumerate(names):
            if name.startswith("note_rx_"):
                X[:, j] = 0
                X[rows, j] = d["hist_note_rx"][selected, drugs[name[len("note_rx_"):]]]
            elif name.startswith("note_dose_"):
                X[:, j] = 0
                X[rows, j] = d["hist_note_dose"][selected, drugs[name[len("note_dose_"):]]]
            elif name == "note_has":
                X[:, j] = has
            elif name == "note_gap":
                X[:, j] = 0
                X[rows, j] = np.log1p(np.clip(d[f"hist_gap_{split}"][rows, slot[rows]], 0, None))
            elif name.startswith("note_"):
                raise ValueError(f"Unrecognised note feature: {name}")
        counts[split] = dict(note_slots_before=int(prior.sum()), note_slots_usable=int(usable.sum()),
                             admissions_with_unavailable_notes=int((prior & ~usable).any(1).sum()),
                             admissions_with_usable_notes=int(has.sum()))
    meta["note_availability"] = dict(policy="latest-discharge-note-storetime <= current-admission",
                                      unknown_times="excluded", counts=counts)
    return counts


def clean_nn(source, output, times_path):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    d = load_dataset(str(source))
    with np.load(times_path) as times:
        counts = restrict_notes(d, times)
    meta = d.pop("meta")
    save_dataset(str(output), d, meta)
    print(json.dumps(dict(clean_dataset=str(output), counts=counts)), flush=True)


def clean_flat(source, output, clean_reference):
    """Give XGBoost exactly the same corrected note inputs, matched by admission ID and drug name."""
    if Path(output).exists():
        raise FileExistsError(output)
    d, reference = load_dataset(str(source)), load_dataset(str(clean_reference))
    if not reference["meta"].get("note_availability"):
        raise ValueError("Reference dataset has not been corrected for note availability")
    if d["meta"]["top_drugs"] != reference["meta"]["top_drugs"]:
        raise ValueError("Different drug vocabularies")
    original = {n: j for j, n in enumerate(d["meta"]["feature_names"]) if n.startswith("note_")}
    corrected = {n: j for j, n in enumerate(reference["meta"]["feature_names"]) if n.startswith("note_")}
    if original.keys() != corrected.keys():
        raise ValueError("Different note feature vocabularies")
    for split in ("train", "test"):
        for key in ("hadm", "groups", "y_class", "y_reg", "dose_ok"):
            if not np.array_equal(d[f"{key}_{split}"], reference[f"{key}_{split}"]):
                raise ValueError(f"Misaligned {key} in {split}")
        for name, j in original.items():
            d[f"X_{split}"][:, j] = reference[f"X_{split}"][:, corrected[name]]
    d["meta"]["note_availability"] = reference["meta"]["note_availability"]
    meta = d.pop("meta")
    save_dataset(str(output), d, meta)
    print(f"Corrected flat dataset: {output}", flush=True)
