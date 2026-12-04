# Published numerical snapshot

These files are generated from saved experiment CSVs by `scripts/export_results.py`.

| File | Contents |
|---|---|
| `training_schedules.csv` | Historical 20-medication patient-CV schedule comparison |
| `synthetic_by_seed.csv` | Synthetic metrics and model differences for every recorded seed |
| `synthetic_summary.csv` | Means across seeds by latent structure, training size and frequency bucket |
| `clinical_summary.csv` | Historical MIMIC and external model summaries, with actual seed counts and protocol labels |
| `clinical_by_seed.csv` | The corresponding individual-seed aggregate metrics |
| `stage2_cv_summary.csv` | Corrected development CV, including how many folds actually finished |
| `stage2_cv_by_fold.csv` | Individual completed development folds |
| `manifest.json` | Snapshot time, source-file hashes, output hashes, scope and interpretation limits |

All rows describe an experiment, fold, seed or medication-frequency group. There are no patient identifiers, patient-level arrays, note extracts, individual predictions or model weights. Missing or unfinished comparisons are not represented as final results.

Historical clinical metrics are exploratory and precede the discharge-note timing correction. `docs/RESULTS.md` separates them from corrected development CV. All summary scores are means of separately evaluated runs; they are not scores of averaged predictions or ensembles.
