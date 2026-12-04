# Model, training schedules and evaluation

## Two prediction tasks

The neural model shares patient representations across medications and between prescription classification and dose prediction. XGBoost trains separate models per medication. Dose regression is evaluated on observed doses of truly prescribed medications.

The joint objective is `L = L_prescription + lambda(t) * L_dose`. Dose targets are standardized per medication for neural training. Dose loss is computed from the raw regression output, before the prescription mask. The two tasks interact through shared learned features; masking the final output does not create a direct dose-loss gradient into the prescription head.

## Connection to the original phase experiments

The original notebooks and historical CV compare the following schedules. The names are implemented in `STRATEGIES` in `src/train_nn.py`.

| Strategy | First part | Second part |
|---|---|---|
| `class_then_reg_frozen` | Prescription task | Dose task, prescription head frozen |
| `reg_then_class_frozen` | Dose task | Prescription task, dose head frozen |
| `class_then_reg_frozen_trunk` | Prescription task | Dose task, shared encoder/MoE and prescription head frozen |
| `reg_then_class_frozen_trunk` | Dose task | Prescription task, shared encoder/MoE and dose head frozen |
| `class_then_reg_finetune` | Prescription task | Both tasks, all blocks trainable |
| `reg_then_class_finetune` | Dose task | Both tasks, all blocks trainable |
| `joint` | Both tasks throughout, constant dose-loss weight | Same |
| `alternating` | Five-epoch prescription/dose blocks | Repeated alternation |
| `joint_curriculum` | Both tasks, growing dose-loss weight | Same |

Freezing only a head while updating the shared representation can degrade the first task. Joint and fine-tuning schedules provided useful compromises in the original experiments. `joint_curriculum` was retained for subsequent studies; it was not uniformly best on every metric. The latest architecture comparison does not repeat the entire schedule comparison on the 300-medication dataset.

The base schedules have a 60-epoch total budget before `--epoch-scale` and early stopping. The corrected clinical development runs use at most 30 epochs and a dose-loss weight growing from 0 to 0.1. The recorded long-tail synthetic comparison uses the same schedule family with its own training budget and the default final weight 0.5. Dose-level training uses a growing classification-loss weight, reaching 0.3 in the recorded 16-epoch runs.

## Metric definitions

- **AUC:** mean prescription ROC AUC over medications with evaluable labels.
- **F1_t:** prescription F1 with per-medication thresholds selected on the inner validation set. It differs from F1 at a fixed threshold of 0.5.
- **R2_drug_macro:** mean continuous-dose R-squared over medications passing the dose-variability criterion. Historical full MIMIC summaries contain 238 such medications.
- **Dose-level accuracy:** accuracy within a medication, then averaged across eligible medications.
- **Dose-level macro-F1:** macro-F1 over observed classes within a medication, then averaged across eligible medications. It is not prescription F1.

Dose levels are the three most frequent training doses and an "other" class. Ambiguous first prescriptions are excluded. The historical MIMIC dose-level evaluation contains 197 eligible medications.

## Corrected development CV

The `stage2` experiment uses 60,000 training patients / 140,407 admissions, 300 medications, three matched patient folds and seed 42. The original held-out test is not used. Inner validation selects epochs and thresholds. Per-drug epoch selection uses inner labels only; outer labels are used for scoring.

A discharge document is usable only if its storage time is no later than the new admission. Unknown times are excluded. Because old parser caches do not identify an exact note row, the maximum storage time for the historical admission is used conservatively. XGBoost receives the same corrected note information in its flat inputs.

Four neural configurations share the schedule and folds: baseline MoE; MoE with an own-medication classifier block; that block plus class balancing; and a residual MLP with the block and balancing. Improvements in AUC can come with lower prescription F1 or dose R-squared.

## Interpretation limits

The shared-latent synthetic scenario tests information sharing, and the independent-latent scenario is a negative control. A synthetic advantage does not establish clinical superiority or show that curriculum itself causes the advantage.

Historical MIMIC and external results predate the note-availability correction, and model development repeatedly inspected the old MIMIC test. eICU experiments retrain the architecture on eICU; they do not transfer fixed MIMIC-trained weights. Hospital-held-out dose regressions have strongly negative R-squared values and require further diagnosis. Cross-seed standard deviations are not patient-level confidence intervals.
