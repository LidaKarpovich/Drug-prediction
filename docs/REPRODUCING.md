# Reproducing the experiments

Run all commands from the repository root. Start with the synthetic experiment in the README and run the test suite before launching a long clinical run.

## Clinical prerequisites

Use the credentialed datasets and local layout in [data/README.md](../data/README.md). Clinical preprocessing is expensive and can require substantially more memory than the source tables' compressed sizes. The scripts use the existing local download and cache; no clinical data is distributed here.

## Construct the 300-medication MIMIC inputs

The current builder fits vocabularies and preprocessing on training patients. `--pre-admit` places pre-admission prescriptions among features and uses prescriptions starting in the first 24 hours as targets. `--export-history` exports the previous admissions for the neural history encoder; `--hist-agg` produces flat history summaries for XGBoost.

```bash
python src/build_dataset.py --task admission24 --pre-admit --export-history \
  --n-drugs 300 --n-candidates 800 --out data/ds8_adm24_300.npz
python src/build_dataset.py --task admission24 --pre-admit --hist-agg \
  --n-drugs 300 --n-candidates 800 --out data/ds8agg_adm24_300.npz

python src/add_text_features.py --data data/ds8_adm24_300.npz \
  --notes --out data/ds9n2_adm24_300.npz
python src/add_text_features.py --data data/ds8_adm24_300.npz \
  --notes-hist --out data/ds10n2_adm24_300.npz
python src/append_cols.py data/ds10n2_adm24_300.npz data/ds9n2_adm24_300.npz \
  note_ data/ds11n2_adm24_300.npz
python src/append_cols.py data/ds8agg_adm24_300.npz data/ds9n2_adm24_300.npz \
  note_ data/ds9nagg2_adm24_300.npz
```

The `ds*` names are identifiers used by the recorded launch configuration. Rebuilding with a changed dataset or source version can change the resulting cohort; retain metadata and record checksums for new runs.

## Corrected 60,000-patient development experiment

Install the provided tuned baseline configuration at the path expected by the runner:

```bash
mkdir -p results/xgb_tune
cp configs/xgboost_tuned.json results/xgb_tune/best_params.json
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  python -u src/run_stage2.py --out results/stage2_asof_60k \
    --patients 60000 --folds 3 --epochs 30 --threads 4
```

The runner constructs a training-only development subset, removes unavailable discharge notes, aligns the neural and tree inputs, and runs four neural variants followed by XGBoost. It verifies the plan when an output directory already exists. Completed folds are reused on restart. Current XGBoost checkpointing stores completed folds, not intermediate medications; interrupting a fold can require recomputing that fold.

The current timestamp-cache check records source file identity. Reuse the same source files or choose a fresh cache when rebuilding from different downloads.

## Historical training-schedule comparison

For a locally prepared 20-medication dataset, compare all nine schedules on patient folds:

```bash
python src/train_nn.py --data data/ds4_adm24.npz --strategies all \
  --seeds 42 --patients 0 --normalize-doses --arch wide --no-test \
  --out results/schedule_comparison
python src/train_xgb.py --data data/ds4_adm24.npz --seeds 42 --patients 0 \
  --jobs 4 --no-test --out results/schedule_comparison
```

This example explains the interfaces. Match dataset versions, preprocessing, configuration and source-code version to reproduce a particular historical table. The corrected 300-medication experiment is a separate protocol, not an identical rerun of the historical 20-medication comparison.

## Dose levels and external validation

`src/build_dose_levels.py --help`, `src/train_levels.py --help`, and `src/train_levels_xgb.py --help` document the dose-level interfaces. Construct levels using training doses and keep the same eligible-medication set when comparing models.

`src/build_eicu.py --split patient` and `--split hospital` construct the two eICU settings. The temporal MIMIC builder accepts `--temporal-test '2017 - 2019'`. External comparisons retrain each model on that dataset's training split. Historical external metrics in the snapshot should not be mixed with corrected development CV scores.

## Export an updated numerical snapshot

```bash
python scripts/export_results.py --source-root /path/to/research/workspace
```

This reads only fixed aggregate CSV paths and writes the public result tables, their source hashes and `docs/RESULTS.md`. It does not start training or read patient arrays. The existing tables remain available when no original local workspace is present.
