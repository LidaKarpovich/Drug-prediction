"""Unavailable discharge documents must affect neither flat nor sequential model inputs."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from note_availability import restrict_notes
from train_nn import HistoryEncoder


class NoteAvailabilityTests(unittest.TestCase):
    def test_flat_features_fall_back_to_latest_available_note_and_keep_labels(self):
        names = ["clinical", "note_rx_A", "note_rx_B", "note_dose_A", "note_dose_B", "note_has", "note_gap"]
        d = dict(meta=dict(feature_names=names, top_drugs=["A", "B"]),
                 hadm_all=np.array([10, 20]), hist_note_has=np.ones(2, np.uint8),
                 hist_note_rx=np.array([[1, 0], [0, 1]], np.uint8),
                 hist_note_dose=np.array([[2, 0], [0, 4]], np.float32),
                 X_train=np.full((3, len(names)), 333., np.float32), X_test=np.empty((0, len(names)), np.float32),
                 hadm_train=np.array([30, 40, 99]), hadm_test=np.array([], np.int64),
                 hist_idx_train=np.array([[1, 0], [1, 0], [1, 0]]), hist_idx_test=np.empty((0, 2), np.int64),
                 hist_gap_train=np.array([[1, 10], [3, 20], [1, 1]], np.float32),
                 hist_gap_test=np.empty((0, 2), np.float32), y_class_train=np.array([[1, 0], [0, 1], [1, 1]]))
        times = dict(hadm=np.array([10, 20, 30, 40]), admit_s=np.array([10, 20, 200, 300]),
                     note_store_s=np.array([110, 210, 1000, 1000]))
        labels = d["y_class_train"].copy()
        restrict_notes(d, times)
        np.testing.assert_array_equal(d["hist_note_available_train"], [[0, 1], [1, 1], [0, 0]])
        np.testing.assert_array_equal(d["X_train"][:, 1:5], [[1, 0, 2, 0], [0, 1, 0, 4], [0, 0, 0, 0]])
        np.testing.assert_array_equal(d["X_train"][:, 5], [1, 1, 0])
        np.testing.assert_allclose(d["X_train"][:, 6], np.log1p([10, 3, 0]))
        np.testing.assert_array_equal(d["X_train"][:, 0], 333)
        np.testing.assert_array_equal(d["y_class_train"], labels)

    def test_late_note_channels_cannot_change_history_encoder_output(self):
        torch.manual_seed(7)
        notes = dict(rx=np.ones((1, 2), np.uint8), dose_z=np.ones((1, 2), np.float32),
                     known=np.ones((1, 2), np.uint8), has=np.ones(1, np.uint8), availability_in_x=True)
        encoder = HistoryEncoder(n_main=2, L=1, rx=np.ones((1, 2), np.uint8),
                                 dose_z=np.zeros((1, 2), np.float32), adm=np.zeros((1, 1), np.float32),
                                 latent=4, notes=notes)
        encoder.eval()
        with torch.no_grad():
            encoder.drug_out.weight.normal_()
            encoder.adm_out.weight.normal_()
            x = torch.tensor([[0., 0., 0., 1., 0.]])  # index, gap, note unavailable
            z = torch.zeros(1, 4)
            before = encoder(x, z)
            encoder.n_rx.zero_()
            encoder.n_dose.fill_(100)
            encoder.n_known.zero_()
            after = encoder(x, z)
        for a, b in zip(before, after):
            torch.testing.assert_close(a, b)


if __name__ == "__main__":
    unittest.main()
