"""Prepare a memory-efficient training-only subset; never read the original test arrays.

Retain only history rows belonging to selected training admissions or referenced by them.
The output contains empty test arrays and must be used with train_nn.py --no-test.
"""
import argparse
import json
from pathlib import Path
import zipfile

import numpy as np

from common import save_dataset, subsample_idx


def take_rows(archive, key, indices):
    """Stream an NPY member of a compressed NPZ, avoiding the full multi-GB feature matrix."""
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) > 1 and np.any(indices[1:] <= indices[:-1]):
        raise ValueError("Row indices must be sorted and unique")
    with archive.open(key + ".npy") as stream:
        version = np.lib.format.read_magic(stream)
        reader = {(1, 0): np.lib.format.read_array_header_1_0,
                  (2, 0): np.lib.format.read_array_header_2_0}.get(version)
        if reader is None:
            raise ValueError(f"Unsupported NPY version {version}")
        shape, fortran, dtype = reader(stream)
        if dtype.hasobject:
            raise ValueError("Expected a numeric array")
        if len(indices) and (indices[0] < 0 or indices[-1] >= shape[0]):
            raise IndexError("Row index outside the source array")
        if fortran:
            # Pandas-derived history tables may be column-major; these are much smaller than X_train.
            data = stream.read()
            if len(data) != int(np.prod(shape)) * dtype.itemsize:
                raise EOFError(f"Truncated array {key}")
            return np.frombuffer(data, dtype=dtype).reshape(shape, order="F")[indices].copy()
        out = np.empty((len(indices),) + shape[1:], dtype=dtype)
        row_bytes = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
        chunk_rows = max(1, 16 * 1024 * 1024 // row_bytes)
        for start in range(0, shape[0], chunk_rows):
            count = min(chunk_rows, shape[0] - start)
            data = stream.read(count * row_bytes)
            if len(data) != count * row_bytes:
                raise EOFError(f"Truncated array {key}")
            a, b = np.searchsorted(indices, [start, start + count])
            if b > a:
                block = np.frombuffer(data, dtype=dtype).reshape((count,) + shape[1:])
                out[a:b] = block[indices[a:b] - start]
    return out


def prepare(source, output, patients):
    if output.exists():
        raise FileExistsError(output)
    arrays = {}
    with np.load(source, allow_pickle=False) as z, zipfile.ZipFile(source) as archive:
        meta = json.loads(str(z["meta_json"]))
        groups = z["groups_train"]
        selected = subsample_idx(groups, patients)
        for key in z.files:
            if key.endswith("_train"):
                value = take_rows(archive, key, selected)
                arrays[key] = value
                arrays[key[:-6] + "_test"] = np.empty((0,) + value.shape[1:], dtype=value.dtype)
        if "hist_idx_train" in arrays:
            old_idx = arrays["hist_idx_train"]
            referenced = old_idx[old_idx >= 0]
            all_hadm = z["hadm_all"]
            current = np.flatnonzero(np.isin(all_hadm, arrays["hadm_train"]))
            hist_rows = np.union1d(referenced, current)
            arrays["hadm_all"] = all_hadm[hist_rows]
            for key in z.files:
                if key.startswith("hist_") and not key.endswith(("_train", "_test")):
                    arrays[key] = take_rows(archive, key, hist_rows)
            remap = np.full(len(all_hadm), -1, dtype=np.int32)
            remap[hist_rows] = np.arange(len(hist_rows), dtype=np.int32)
            arrays["hist_idx_train"] = np.where(old_idx >= 0, remap[old_idx.clip(min=0)], -1)
        meta.update(n_train_subjects=int(len(np.unique(groups[selected]))), n_test_subjects=0,
                    development_only=True,
                    development_subset=dict(source=str(source.resolve()), patients_requested=patients,
                                            original_test_arrays_read=False))
    output.parent.mkdir(parents=True, exist_ok=True)
    save_dataset(str(output), arrays, meta)
    print(json.dumps(dict(output=str(output), train_admissions=len(selected),
                          train_patients=meta["n_train_subjects"], test_admissions=0,
                          history_rows=len(arrays.get("hadm_all", []))), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--patients", type=int, default=20000)
    args = parser.parse_args()
    prepare(args.data, args.out, args.patients)
