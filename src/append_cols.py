"""Дописать к датасету A признаки-хвост датасета B (те же строки): python src/append_cols.py A B prefix1,prefix2 OUT"""
import sys
import numpy as np
from common import load_dataset, save_dataset
a, b, prefixes, out = sys.argv[1], sys.argv[2], tuple(sys.argv[3].split(",")), sys.argv[4]
A, B = load_dataset(a), load_dataset(b)
assert (A["hadm_train"] == B["hadm_train"]).all() and (A["hadm_test"] == B["hadm_test"]).all()
nb = B["meta"]["feature_names"]
cols = [j for j, n in enumerate(nb) if n.startswith(prefixes)]
meta = A.pop("meta")
for s in ("train", "test"):
    A[f"X_{s}"] = np.hstack([A[f"X_{s}"], B[f"X_{s}"][:, cols]]).astype(np.float32)
meta["feature_names"] = list(meta["feature_names"]) + [nb[j] for j in cols]
meta["n_features"] = len(meta["feature_names"])
save_dataset(out, A, meta)
print(f"+{len(cols)} -> {meta['n_features']} | {out}")
