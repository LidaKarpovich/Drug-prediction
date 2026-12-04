"""Regression checks for the CV/final per-drug epoch-selection mismatch."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import train_nn as training


class CaptureProgress:
    def __init__(self):
        self.rows = []

    def skip(self, *args):
        return False

    def save(self, row, seconds):
        self.rows.append(row)
        return "done"


class CVSelectionTests(unittest.TestCase):
    def run_fake_fold(self, per_drug, directory):
        y = np.array([[1, 0], [0, 1]] * 4, dtype=np.float32)
        dose = y * np.arange(1, 9, dtype=np.float32)[:, None]
        x = torch.from_numpy(np.hstack([y, dose]))
        groups = np.arange(8)
        args = SimpleNamespace(k_folds=2, strategies=["joint"], reg_mask=np.ones(2, bool),
                               ref_idx=None, per_drug_es=per_drug, out=directory)
        progress = CaptureProgress()

        def fit(X, yc, yr, ym, fit_groups, *positional, pd_es=None):
            np.testing.assert_array_equal(fit_groups, groups[:4])
            self.assertEqual(len(yc), 4)  # Outer-fold labels never enter the fitting call.
            if pd_es is not None:
                selected = pd_es["X_te"].numpy()
                pd_es.update(P_te=selected[:, :2], R_te=selected[:, 2:],
                             ep_auc=np.array([1, 2]), ep_r2=np.array([2, 1]))
            return object(), None, np.full(2, 0.5), np.arange(4), [2]

        def predict(model, X, *args):
            values = X.numpy()
            p = 1 - values[:, :2]  # The global checkpoint is intentionally worse.
            r = np.zeros_like(p)
            return p, r, r

        with patch.object(training, "make_group_folds", return_value=[(np.arange(4), np.arange(4, 8))]), \
             patch.object(training, "fit_eval_model", side_effect=fit), \
             patch.object(training, "predict", side_effect=predict):
            training.run_cv(x, torch.from_numpy(y), torch.from_numpy(dose), torch.from_numpy(y),
                            groups, 42, args, 4, 2, torch.device("cpu"), progress)
        return progress.rows[0]

    def test_outer_cv_uses_inner_selected_per_drug_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = self.run_fake_fold(True, tmp)
            self.assertEqual(row["val_auc"], 1.0)
            self.assertEqual(row["val_r2_drug_macro"], 1.0)
            diagnostic = json.loads((Path(tmp) / "cv_selection.jsonl").read_text())
            self.assertEqual(diagnostic["global_epoch_metrics"]["auc"], 0.0)

    def test_global_cv_is_unchanged_without_the_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            row = self.run_fake_fold(False, tmp)
            self.assertEqual(row["val_auc"], 0.0)
            self.assertFalse((Path(tmp) / "cv_selection.jsonl").exists())

    def test_resume_rejects_cv_from_before_the_fix(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "cv_raw.csv").write_text("strategy,seed,fold\njoint,42,1\n")
            args = SimpleNamespace(out=tmp, per_drug_es=True, val_frac=0.1, patience=8, resume=True)
            with self.assertRaisesRegex(ValueError, "predates"):
                training.save_run_config(args)


if __name__ == "__main__":
    unittest.main()
