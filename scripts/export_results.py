"""Export only aggregate metrics from known experiment CSVs; never read patient arrays."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics


BUCKETS = {'частые (>=5%)': 'frequent (>=5%)', 'средние (1-5%)': 'medium (1-5%)',
           'редкие (<1%)': 'rare (<1%)', 'все': 'all'}
METRICS = ['auc', 'f1_t', 'r2_drug_macro', 'level_acc', 'level_f1']


class Exporter:
    def __init__(self, source, output):
        self.source = source.resolve()
        self.output = output.resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.sources = {}
        self.outputs = {}

    def read(self, relative, multiheader=False):
        path = self.source / relative
        data = path.read_bytes()
        self.sources[str(relative)] = {'sha256': hashlib.sha256(data).hexdigest(),
                                       'bytes': len(data)}
        stream = io.StringIO(data.decode('utf-8-sig'))
        if not multiheader:
            return list(csv.DictReader(stream))
        rows = list(csv.reader(stream))
        keys = ['strategy'] + [f'{a}_{b}' for a, b in zip(rows[0][1:], rows[1][1:])]
        return [dict(zip(keys, row)) for row in rows[3:] if row]

    def write(self, name, rows, fields):
        path = self.output / name
        with path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        self.outputs[name] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                              'rows': len(rows)}


def mean(values):
    return statistics.mean(values)


def finite(row, key):
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f'Non-finite aggregate {key}')
    return value


def export_synthetic(exporter):
    relative = Path('results/synth_tail/summary.csv')
    if not (exporter.source / relative).is_file():
        return []
    original = exporter.read(relative)
    fields = ['structure', 'seed', 'n_train', 'bucket', 'n_drugs', 'auc_nn', 'f1_t_nn', 'r2_nn',
              'auc_xgb', 'f1_t_xgb', 'r2_xgb', 'nn_wins_auc', 'd_auc', 'd_f1_t', 'd_r2']
    rows = []
    for row in original:
        for key in ['auc', 'f1_t', 'r2']:
            if not math.isclose(finite(row, 'd_' + key),
                                finite(row, key + '_nn') - finite(row, key + '_xgb'),
                                rel_tol=1e-6, abs_tol=1e-7):
                raise ValueError(f'Inconsistent saved synthetic difference: {key}')
        out = {k: row[k] for k in fields}
        out['bucket'] = BUCKETS[out['bucket']]
        rows.append(out)
    exporter.write('synthetic_by_seed.csv', rows, fields)
    groups = {}
    for row in rows:
        key = (row['structure'], int(row['n_train']), row['bucket'])
        groups.setdefault(key, []).append(row)
    stats = []
    numeric = fields[4:]
    for (structure, n_train, bucket), group in sorted(groups.items()):
        if len({r['seed'] for r in group}) != len(group):
            raise ValueError('Duplicate synthetic seed in group')
        out = dict(structure=structure, n_train=n_train, bucket=bucket, n_seeds=len(group))
        out.update({k + '_mean': mean([finite(r, k) for r in group]) for k in numeric})
        stats.append(out)
    exporter.write('synthetic_summary.csv', stats,
                   ['structure', 'n_train', 'bucket', 'n_seeds'] + [k + '_mean' for k in numeric])
    return stats


def export_clinical(exporter):
    specs = [
        ('MIMIC_random', 'continuous_dose', 'DrugMoE', 'results/ds8_hist/nn_n2_s*/test_metrics.csv', 'historical_exploratory'),
        ('MIMIC_random', 'continuous_dose', 'DrugMoE_auc_config', 'results/ds8_hist/nn_tauc_s*/test_metrics.csv', 'historical_exploratory'),
        ('MIMIC_random', 'continuous_dose', 'DrugMoE_joint_tuned', 'results/ds8_hist/nn_t_s*/test_metrics.csv', 'historical_exploratory'),
        ('MIMIC_random', 'continuous_dose', 'DrugMoE_r2_config', 'results/ds8_hist/nn_tr2_s*/test_metrics.csv', 'historical_exploratory'),
        ('MIMIC_random', 'continuous_dose', 'XGBoost_tuned', 'results/ds8_hist/xgbt_s*/xgb_test_metrics.csv', 'historical_exploratory'),
        ('MIMIC_random', 'dose_level', 'DrugMoE', 'results/ds8_hist/lv_nn_n2_s*/test_metrics.csv', 'historical_exploratory'),
        ('MIMIC_random', 'dose_level', 'XGBoost_tuned', 'results/ds8_hist/lvt_xgb_s*/test_metrics.csv', 'historical_exploratory'),
    ]
    for prefix, cohort in [('temporal', 'MIMIC_temporal'), ('eicu', 'eICU_patient'), ('eicu_hosp', 'eICU_hospital')]:
        for kind, model, filename in [('nn', 'DrugMoE', 'test_metrics.csv'), ('xgb', 'XGBoost_tuned', 'xgb_test_metrics.csv')]:
            specs.append((cohort, 'continuous_dose', model,
                          f'results/validation/{prefix}_{kind}_s*/{filename}', 'external_exploratory'))
            specs.append((cohort, 'dose_level', model,
                          f'results/validation/{prefix}_lv_{kind}_s*/test_metrics.csv', 'external_exploratory'))
    by_seed, summaries = [], []
    for cohort, task, model, pattern, protocol in specs:
        group = []
        keys = METRICS[:3] if task == 'continuous_dose' else METRICS[3:]
        for path in sorted(exporter.source.glob(pattern)):
            relative = path.relative_to(exporter.source)
            raw = exporter.read(relative)
            if len(raw) != 1:
                raise ValueError(f'Expected one aggregate run row: {relative}')
            seed = int(re.search(r'_s(\d+)$', path.parent.name).group(1))
            row = dict(cohort=cohort, task=task, model=model, protocol=protocol, seed=seed,
                       source_file=str(relative), **{k: '' for k in METRICS})
            row.update({k: finite(raw[0], k) for k in keys})
            by_seed.append(row)
            group.append(row)
        if not group:
            continue
        if len({r['seed'] for r in group}) != len(group):
            raise ValueError('Duplicate clinical seed in group')
        out = dict(cohort=cohort, task=task, model=model, protocol=protocol, n_seeds=len(group),
                   **{k + suffix: '' for k in METRICS for suffix in ['_mean', '_sd']})
        for key in keys:
            values = [r[key] for r in group]
            out[key + '_mean'] = mean(values)
            out[key + '_sd'] = statistics.stdev(values) if len(values) > 1 else ''
        summaries.append(out)
    exporter.write('clinical_by_seed.csv', by_seed,
                   ['cohort', 'task', 'model', 'protocol', 'seed', *METRICS, 'source_file'])
    exporter.write('clinical_summary.csv', summaries,
                   ['cohort', 'task', 'model', 'protocol', 'n_seeds'] +
                   [k + suffix for k in METRICS for suffix in ['_mean', '_sd']])
    return summaries


def export_stage2(exporter):
    folder = Path('results/stage2_asof_60k_20261130')
    by_fold, summaries = [], []
    keys = ['val_auc', 'val_f1_t', 'val_r2_drug_macro']
    for name in ['baseline', 'own_drug', 'own_drug_balanced', 'resnet_own_drug_balanced', 'xgboost']:
        filename = 'xgb_cv_raw.csv' if name == 'xgboost' else 'cv_raw.csv'
        relative = folder / name / filename
        if not (exporter.source / relative).is_file():
            continue
        group = []
        for raw in exporter.read(relative):
            if int(raw['seed']) != 42 or not 1 <= int(raw['fold']) <= 3:
                raise ValueError('Unexpected development seed or fold')
            row = dict(model=name, seed=int(raw['seed']), fold=int(raw['fold']),
                       source_file=str(relative), **{k: finite(raw, k) for k in keys})
            by_fold.append(row)
            group.append(row)
        if not group:
            continue
        if len({(r['seed'], r['fold']) for r in group}) != len(group):
            raise ValueError('Duplicate development fold')
        out = dict(model=name, protocol='corrected_train_only_cv', n_folds=len(group),
                   expected_folds=3, status='complete' if len(group) == 3 else 'partial')
        for key in keys:
            values = [r[key] for r in group]
            out[key + '_mean'] = mean(values)
            out[key + '_sd'] = statistics.stdev(values) if len(values) > 1 else ''
        summaries.append(out)
    exporter.write('stage2_cv_by_fold.csv', by_fold, ['model', 'seed', 'fold', *keys, 'source_file'])
    exporter.write('stage2_cv_summary.csv', summaries,
                   ['model', 'protocol', 'n_folds', 'expected_folds', 'status'] +
                   [k + suffix for k in keys for suffix in ['_mean', '_sd']])
    return summaries


def export_schedules(exporter):
    relative = Path('results/ds4adm_full/all_cv_summary.csv')
    rows = []
    if (exporter.source / relative).is_file():
        for raw in exporter.read(relative, multiheader=True):
            out = dict(strategy=raw['strategy'], protocol='historical_20_drug_cv')
            out.update({k + suffix: finite(raw, k + suffix)
                        for k in ['val_auc', 'val_f1_t', 'val_r2_drug_macro']
                        for suffix in ['_mean', '_std']})
            rows.append(out)
    exporter.write('training_schedules.csv', rows,
                   ['strategy', 'protocol'] + [k + suffix
                    for k in ['val_auc', 'val_f1_t', 'val_r2_drug_macro'] for suffix in ['_mean', '_std']])
    return rows


def fmt(value):
    return '' if value == '' else f'{float(value):.4f}'


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |',
                      *['| ' + ' | '.join(str(v) for v in row) + ' |' for row in rows]])


def write_report(repo, timestamp, synth, clinical, stage, schedules):
    text = ['# Verified experiment results', '', f'Snapshot generated: {timestamp}.', '',
            'All numbers below are computed from the exported aggregate CSVs. Seed counts and fold counts are shown explicitly. These are averages of separately evaluated runs, not ensemble scores.', '',
            '## Controlled synthetic comparison', '',
            '100-medication shared/independent-latent experiments; the notebook control has 10 medications. The table averages across all medications. The CSVs additionally contain frequency groups and individual seeds.', '',
            table(['Structure', 'Training size', 'Seeds', 'NN AUC', 'XGB AUC', 'NN dose R2', 'XGB dose R2'],
                  [[r['structure'], r['n_train'], r['n_seeds'], fmt(r['auc_nn_mean']), fmt(r['auc_xgb_mean']),
                    fmt(r['r2_nn_mean']), fmt(r['r2_xgb_mean'])] for r in synth if r['bucket'] == 'all']), '',
            'The shared-latent advantage is conditional: the independent-latent control favors XGBoost. It does not show that the chosen training schedule is universally optimal.', '',
            '## Historical clinical comparison: continuous dose', '',
            'These exploratory evaluations precede the MIMIC discharge-note timing correction. The old MIMIC test also informed development. External eICU models are retrained on eICU. Scores from different datasets or protocols are not directly comparable.', '',
            table(['Dataset', 'Model', 'Seeds', 'AUC', 'Prescription F1_t', 'Dose R2'],
                  [[r['cohort'], r['model'], r['n_seeds'], fmt(r['auc_mean']), fmt(r['f1_t_mean']),
                    fmt(r['r2_drug_macro_mean'])] for r in clinical if r['task'] == 'continuous_dose']), '',
            'Hospital-held-out eICU dose regressions are strongly negative and need further diagnosis. They must not be presented as successful transfer or clinical validation.', '',
            '## Historical clinical comparison: dose levels', '',
            'Accuracy and macro-F1 are averaged over eligible medications. Level macro-F1 is a different target from prescription F1.', '',
            table(['Dataset', 'Model', 'Seeds', 'Level accuracy', 'Level macro-F1'],
                  [[r['cohort'], r['model'], r['n_seeds'], fmt(r['level_acc_mean']), fmt(r['level_f1_mean'])]
                   for r in clinical if r['task'] == 'dose_level']), '',
            '## Corrected development CV', '',
            '60,000 training patients, 140,407 admissions, 300 medications, matched patient folds, seed 42. The original final test is not used. All four neural variants use joint_curriculum. Completed folds only are exported; an incomplete matched XGBoost comparison does not establish superiority over XGBoost.', '',
            table(['Model', 'Completed folds', 'Status', 'AUC', 'Prescription F1_t', 'Dose R2'],
                  [[r['model'], f"{r['n_folds']}/{r['expected_folds']}", r['status'],
                    fmt(r['val_auc_mean']), fmt(r['val_f1_t_mean']), fmt(r['val_r2_drug_macro_mean'])]
                   for r in stage]), '',
            '## Historical training-schedule study', '',
            '20-medication patient CV. This is the earlier schedule experiment, not the corrected 300-medication comparison. In particular, joint_curriculum is a working compromise rather than the best schedule on every individual metric.', '',
            table(['Strategy', 'AUC', 'Prescription F1_t', 'Dose R2'],
                  [[r['strategy'], fmt(r['val_auc_mean']), fmt(r['val_f1_t_mean']),
                    fmt(r['val_r2_drug_macro_mean'])] for r in schedules]), '',
            '## Provenance', '',
            'See [manifest.json](../results/published/manifest.json) for source and output hashes and [the exported CSVs](../results/published/README.md) for full numerical precision and per-run values. No source NPZ files, patient rows, note text, predictions or weights are exported. Cross-seed standard deviations do not replace patient-level confidence intervals.', '']
    (repo / 'docs').mkdir(exist_ok=True)
    (repo / 'docs/RESULTS.md').write_text('\n'.join(text))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    if not (args.source_root / 'results').is_dir():
        parser.error('source-root must contain the local experiment results directory')
    exporter = Exporter(args.source_root, repo / 'results/published')
    synth = export_synthetic(exporter)
    clinical = export_clinical(exporter)
    stage = export_stage2(exporter)
    schedules = export_schedules(exporter)
    if not exporter.sources:
        raise ValueError('No recognized aggregate experiment files were found')
    timestamp = datetime.now(timezone.utc).isoformat()
    manifest = dict(generated_at_utc=timestamp,
                    scope='aggregate experiment metrics only; no patient-level records or model weights',
                    historical_clinical_status='exploratory; predates MIMIC note-availability correction',
                    corrected_cv_status='only completed folds included; final test excluded',
                    sources=exporter.sources, outputs=exporter.outputs)
    (exporter.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    write_report(repo, timestamp, synth, clinical, stage, schedules)
    print(json.dumps({'aggregate_source_files': len(exporter.sources),
                      'tables': {k: v['rows'] for k, v in exporter.outputs.items()}}, indent=2))


if __name__ == '__main__':
    main()
