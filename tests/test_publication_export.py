"""Check the public export boundary and prevent incomplete CV being reported as complete."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from export_results import Exporter, export_clinical, export_stage2


class PublicationExportTests(unittest.TestCase):
    def write_csv(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    def test_only_aggregate_fields_and_sources_enter_public_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output = root / 'source', root / 'output'
            for seed, auc in [(1, 0.8), (2, 0.9)]:
                self.write_csv(source / f'results/ds8_hist/nn_n2_s{seed}/test_metrics.csv',
                               [dict(auc=auc, f1_t=0.4, r2_drug_macro=0.2,
                                     subject_id='PRIVATE_SENTINEL')])
            (source / 'data').mkdir()
            (source / 'data/patients.npz').write_bytes(b'Not a readable dataset')
            self.write_csv(source / 'results/unrelated/patient_rows.csv',
                           [dict(subject_id='PRIVATE_SENTINEL')])
            exporter = Exporter(source, output)
            result = export_clinical(exporter)
            self.assertEqual(len(result), 1)
            self.assertEqual(result[0]['n_seeds'], 2)
            self.assertAlmostEqual(result[0]['auc_mean'], 0.85)
            for path in output.glob('*.csv'):
                self.assertNotIn('subject_id', path.read_text())
                self.assertNotIn('PRIVATE_SENTINEL', path.read_text())
            self.assertEqual(len(exporter.sources), 2)
            self.assertNotIn('PRIVATE_SENTINEL', json.dumps(exporter.sources))

    def test_one_xgboost_fold_is_exported_as_partial(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            relative = 'results/stage2_asof_60k_20261130/xgboost/xgb_cv_raw.csv'
            self.write_csv(root / 'source' / relative,
                           [dict(strategy='xgboost_baseline', seed=42, fold=1,
                                 val_auc=0.8, val_f1_t=0.3, val_r2_drug_macro=0.2)])
            exporter = Exporter(root / 'source', root / 'output')
            result = export_stage2(exporter)
            self.assertEqual(result[0]['n_folds'], 1)
            self.assertEqual(result[0]['expected_folds'], 3)
            self.assertEqual(result[0]['status'], 'partial')


if __name__ == '__main__':
    unittest.main()
