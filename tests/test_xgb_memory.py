"""Memory reductions must preserve inputs, row order and the optional model-return contract."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import train_xgb


class XGBMemoryTests(unittest.TestCase):
    def dataset(self):
        return dict(X_train=np.arange(24, dtype=np.float32).reshape(6, 4),
                    y_class_train=np.ones((6, 2), np.float32), y_reg_train=np.ones((6, 2), np.float32))

    def test_all_rows_reuse_full_feature_buffer(self):
        d = self.dataset()
        original = d["X_train"]
        X, _, _ = train_xgb.training_arrays(d, np.arange(6))
        self.assertTrue(np.shares_memory(X, original))
        np.testing.assert_array_equal(X, original)
        self.assertIsNone(d["X_train"])

    def test_subset_preserves_selected_row_order_and_values(self):
        d = self.dataset()
        expected = [d[k][[4, 1, 3]].copy() for k in ("X_train", "y_class_train", "y_reg_train")]
        actual = train_xgb.training_arrays(d, np.array([4, 1, 3]))
        for a, b in zip(actual, expected):
            np.testing.assert_array_equal(a, b)

    def fit_fake_models(self, return_models):
        alive, peak = weakref.WeakSet(), [0]
        class FakeClassifier:
            best_iteration = 0
            def __init__(self, **kwargs): pass
            def fit(self, X, y, **kwargs): return self
            def predict_proba(self, X):
                return np.tile(np.array([[0.4, 0.6]], np.float32), (len(X), 1))
        class FakeRegressor:
            best_iteration = 0
            def __init__(self, **kwargs):
                alive.add(self)
                peak[0] = max(peak[0], len(alive))
            def fit(self, X, y, **kwargs):
                self.mean = y.mean()
                return self
            def predict(self, X): return np.full(len(X), self.mean, np.float32)
        fake = SimpleNamespace(XGBClassifier=FakeClassifier, XGBRegressor=FakeRegressor)
        args = SimpleNamespace(params_json=None, n_estimators=2, jobs=1, max_depth=2, lr=0.05,
                               min_child_weight=1, es_rounds=2)
        X = np.arange(16, dtype=np.float32).reshape(8, 2)
        y = np.tile(np.array([[0], [1]], np.float32), (4, 5))
        r = y * np.arange(1, 9, dtype=np.float32)[:, None]
        with patch.dict(sys.modules, {"xgboost": fake}):
            result = train_xgb.xgb_fit_predict(X, y, r, y, X, y, r, y, X, 42, args,
                                               return_models=return_models)
        return result, peak[0]

    def test_cv_does_not_retain_all_per_drug_regressors(self):
        _, peak = self.fit_fake_models(False)
        self.assertLessEqual(peak, 2)
        result, peak = self.fit_fake_models(True)
        self.assertEqual(len(result[-1]), 5)
        self.assertEqual(peak, 5)


if __name__ == "__main__":
    unittest.main()
