# DrugMoE: joint prediction of medication prescriptions and doses

Research code for predicting which medications will be prescribed and their doses using a shared neural representation. The project compares a multi-task mixture-of-experts network with independent XGBoost models for each medication.

The repository connects three parts of the study:

1. **Training schedules:** sequential training, freezing, joint fine-tuning, alternating tasks, and joint training with a growing dose-loss weight.
2. **Controlled synthetic experiments:** when sharing information across medications helps, including a control with independent latent states.
3. **Clinical experiments:** MIMIC-IV / MIMIC-IV-ED and separately trained eICU models, including a development protocol that filters discharge notes by their actual availability time.

## Results and current status

Verified numerical summaries are in [docs/RESULTS.md](docs/RESULTS.md) and [results/published](results/published). Every exported source CSV has a recorded SHA-256 checksum in [manifest.json](results/published/manifest.json).

- On synthetic data with shared latent states, DrugMoE improves prediction, especially for rare medications. The independent-state control favors XGBoost.
- In the historical MIMIC-IV comparison, tuned XGBoost has higher prescription AUC and F1. The neural dose-level classifier has a higher mean macro-F1 and slightly lower accuracy.
- The updated development study contains four neural configurations evaluated on the same three patient folds. The matched XGBoost comparison is still incomplete in the exported snapshot.
- Historical clinical and external-validation results are exploratory. They predate the discharge-note timing correction; the old test set was also used during development. They are documented separately from the corrected development CV.

These are research prediction tasks, not validated treatment recommendations.

## Repository layout

| Path | Contents |
|---|---|
| `src/train_nn.py` | DrugMoE, residual alternative, nine training schedules, patient-grouped CV |
| `src/train_xgb.py` | Independent XGBoost prescription and dose models |
| `src/train_levels.py`, `src/train_levels_xgb.py` | Dose-level classification |
| `src/build_dataset.py`, `src/build_eicu.py` | Clinical cohort and feature construction |
| `src/add_text_features.py`, `src/note_availability.py` | Discharge-list parsing and time-availability correction |
| `src/synth.py` | Synthetic generators, training and comparison |
| `src/run_stage2.py` | Corrected 60,000-patient development experiment |
| `configs/` | Recorded neural settings, tuned XGBoost parameters and source-code hashes |
| `scripts/` | Synthetic experiment runner and aggregate-result exporter |
| `tests/` | Regression checks for splits, epoch selection, note availability and model heads |
| `results/published/` | Aggregate metrics and provenance; no patient-level arrays |
| `Lab project*.ipynb` | Original synthetic notebooks and the phase-training study; see [notebook guide](docs/NOTEBOOKS.md) |

## Installation

Use a virtual environment. The recorded local experiments used Python 3.13.5; the automated checks use Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The original notebooks also use JupyterLab, Matplotlib, CatBoost, LightGBM, Optuna and Plotly. Install their optional dependencies with `python -m pip install -r requirements-notebooks.txt`. Start with [Lab project 3.ipynb](Lab%20project%203.ipynb) for the original synthetic training-schedule study; the [notebook guide](docs/NOTEBOOKS.md) describes all versions. These are historical exploratory notebooks; the maintained entry points are the scripts in `src/`.

## Run a synthetic comparison

Synthetic experiments do not require access to clinical data. Preview the commands first:

```bash
python scripts/run_synthetic.py --seeds 1 --sizes 5000 --structures shared indep --dry-run
python scripts/run_synthetic.py --seeds 1 --sizes 5000 --structures shared indep
```

Generation creates the original 80,000-training / 20,000-test pool. `--sizes` controls how many training examples are used. Training includes one classifier and regressor per medication and can take substantial CPU time. The runner skips existing prediction files.

For all recorded sizes and seeds:

```bash
python scripts/run_synthetic.py --seeds 1 2 3 --sizes 5000 20000 80000 --structures shared indep notebook
```

## Reproduce the clinical experiments

Obtain credentialed access to the original PhysioNet datasets before running clinical preprocessing. Dataset versions, folder layout, build commands and the corrected development protocol are described in [docs/REPRODUCING.md](docs/REPRODUCING.md). Training schedules and metric definitions are explained in [docs/PROTOCOL.md](docs/PROTOCOL.md).

Raw clinical tables, derived patient datasets, clinical text, patient-level predictions, and trained clinical model files are kept outside the published repository. See [data/README.md](data/README.md).

## Refresh the published tables

The exporter reads a fixed set of aggregate experiment CSVs from a local research workspace. It does not open clinical NPZ files or patient records.

```bash
python scripts/export_results.py --source-root /path/to/local/research/workspace
```

The snapshot records how many seeds or folds actually exist. Incomplete runs are never filled with estimates. See [results/published/README.md](results/published/README.md) for the exported tables.

## Citation and licensing

Use [CITATION.cff](CITATION.cff) for software attribution and cite each original clinical dataset when reporting results. The existing repository did not specify a software license; this update does not assign a new reuse license. Licensing should be agreed with the authors and laboratory.
