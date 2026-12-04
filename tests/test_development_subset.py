"""The development fixture must not read original test data or break history references."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from common import save_dataset
from prepare_development_subset import prepare, take_rows


class DevelopmentSubsetTests(unittest.TestCase):
    def test_streamed_rows_match_numpy_for_multiple_array_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "source.npz"
            a = np.arange(60, dtype=np.float32).reshape(10, 6)
            b = np.arange(10, dtype=np.int64)
            np.savez_compressed(path, a=a, b=b, c=np.asfortranarray(a))
            with zipfile.ZipFile(path) as archive:
                for name, source in [("a", a), ("b", b), ("c", a)]:
                    np.testing.assert_array_equal(take_rows(archive, name, [0, 4, 9]), source[[0, 4, 9]])

    def test_original_test_arrays_are_never_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "source.npz", Path(tmp) / "dev.npz"
            arrays = dict(X_train=np.arange(12, dtype=np.float32).reshape(4, 3),
                          X_test=np.full((2, 3), 999, np.float32),
                          groups_train=np.array([11, 11, 22, 22]),
                          groups_test=np.array([33, 33]),
                          hadm_train=np.array([101, 102, 201, 202]), hadm_all=np.array([101, 102, 201, 202]),
                          hist_idx_train=np.array([[-1], [0], [-1], [2]]),
                          hist_gap_train=np.ones((4, 1), dtype=np.float32),
                          hist_rx=np.ones((4, 2), dtype=np.uint8))
            save_dataset(str(source), arrays, dict(n_train_subjects=2, n_test_subjects=1))
            npz_type = type(np.load(source))
            original = npz_type.__getitem__

            def guarded_getitem(self, key):
                if key.endswith("_test"):
                    raise AssertionError("Original test arrays must not be read")
                return original(self, key)

            with patch.object(npz_type, "__getitem__", guarded_getitem):
                prepare(source, output, 1)
            with np.load(output) as result:
                self.assertEqual(len(result["X_test"]), 0)
                self.assertEqual(len(np.unique(result["groups_train"])), 1)
                indices = result["hist_idx_train"]
                self.assertEqual(indices[0, 0], -1)
                previous_hadm = result["hadm_all"][indices[1, 0]]
                self.assertEqual(previous_hadm, result["hadm_train"][0])


if __name__ == "__main__":
    unittest.main()
