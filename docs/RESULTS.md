# Verified experiment results

Snapshot generated: 2026-12-04T08:19:12.889440+00:00.

All numbers below are computed from the exported aggregate CSVs. Seed counts and fold counts are shown explicitly. These are averages of separately evaluated runs, not ensemble scores.

## Controlled synthetic comparison

100-medication shared/independent-latent experiments; the notebook control has 10 medications. The table averages across all medications. The CSVs additionally contain frequency groups and individual seeds.

| Structure | Training size | Seeds | NN AUC | XGB AUC | NN dose R2 | XGB dose R2 |
| --- | --- | --- | --- | --- | --- | --- |
| indep | 5000 | 3 | 0.7361 | 0.8190 | 0.1022 | 0.4581 |
| indep | 20000 | 3 | 0.7829 | 0.8599 | 0.2851 | 0.6552 |
| indep | 80000 | 3 | 0.8160 | 0.8778 | 0.4616 | 0.7528 |
| notebook | 5000 | 3 | 0.9391 | 0.9244 | 0.6053 | 0.5187 |
| notebook | 20000 | 3 | 0.9814 | 0.9515 | 0.7552 | 0.6647 |
| notebook | 80000 | 3 | 0.9945 | 0.9934 | 0.8071 | 0.7896 |
| shared | 5000 | 3 | 0.8734 | 0.8338 | 0.6953 | 0.4930 |
| shared | 20000 | 3 | 0.8943 | 0.8682 | 0.8130 | 0.6645 |
| shared | 80000 | 3 | 0.9000 | 0.8848 | 0.8515 | 0.7623 |

The shared-latent advantage is conditional: the independent-latent control favors XGBoost. It does not show that the chosen training schedule is universally optimal.

## Historical clinical comparison: continuous dose

These exploratory evaluations precede the MIMIC discharge-note timing correction. The old MIMIC test also informed development. External eICU models are retrained on eICU. Scores from different datasets or protocols are not directly comparable.

| Dataset | Model | Seeds | AUC | Prescription F1_t | Dose R2 |
| --- | --- | --- | --- | --- | --- |
| MIMIC_random | DrugMoE | 3 | 0.9120 | 0.4558 | 0.2905 |
| MIMIC_random | DrugMoE_auc_config | 3 | 0.9141 | 0.4582 | 0.2782 |
| MIMIC_random | DrugMoE_joint_tuned | 3 | 0.9115 | 0.4548 | 0.2842 |
| MIMIC_random | DrugMoE_r2_config | 3 | 0.9093 | 0.4520 | 0.2884 |
| MIMIC_random | XGBoost_tuned | 3 | 0.9216 | 0.4775 | 0.2934 |
| MIMIC_temporal | DrugMoE | 3 | 0.8690 | 0.3585 | 0.1033 |
| MIMIC_temporal | XGBoost_tuned | 2 | 0.8877 | 0.3910 | 0.0906 |
| eICU_patient | DrugMoE | 3 | 0.8598 | 0.2597 | 0.1498 |
| eICU_patient | XGBoost_tuned | 2 | 0.8705 | 0.2826 | 0.1911 |
| eICU_hospital | DrugMoE | 3 | 0.7665 | 0.1513 | -54.3909 |
| eICU_hospital | XGBoost_tuned | 2 | 0.7786 | 0.1595 | -19.7415 |

Hospital-held-out eICU dose regressions are strongly negative and need further diagnosis. They must not be presented as successful transfer or clinical validation.

## Historical clinical comparison: dose levels

Accuracy and macro-F1 are averaged over eligible medications. Level macro-F1 is a different target from prescription F1.

| Dataset | Model | Seeds | Level accuracy | Level macro-F1 |
| --- | --- | --- | --- | --- |
| MIMIC_random | DrugMoE | 3 | 0.7046 | 0.4846 |
| MIMIC_random | XGBoost_tuned | 3 | 0.7075 | 0.4785 |
| MIMIC_temporal | DrugMoE | 3 | 0.6738 | 0.4297 |
| MIMIC_temporal | XGBoost_tuned | 3 | 0.6766 | 0.4272 |
| eICU_patient | DrugMoE | 3 | 0.6623 | 0.4301 |
| eICU_patient | XGBoost_tuned | 2 | 0.6774 | 0.4634 |
| eICU_hospital | DrugMoE | 3 | 0.5677 | 0.2886 |
| eICU_hospital | XGBoost_tuned | 2 | 0.5831 | 0.3036 |

## Corrected development CV

60,000 training patients, 140,407 admissions, 300 medications, matched patient folds, seed 42. The original final test is not used. All four neural variants use joint_curriculum. Completed folds only are exported; an incomplete matched XGBoost comparison does not establish superiority over XGBoost.

| Model | Completed folds | Status | AUC | Prescription F1_t | Dose R2 |
| --- | --- | --- | --- | --- | --- |
| baseline | 3/3 | complete | 0.8958 | 0.4139 | 0.2270 |
| own_drug | 3/3 | complete | 0.8961 | 0.4164 | 0.2252 |
| own_drug_balanced | 3/3 | complete | 0.8965 | 0.4060 | 0.2161 |
| resnet_own_drug_balanced | 3/3 | complete | 0.8985 | 0.4025 | 0.1782 |

## Historical training-schedule study

20-medication patient CV. This is the earlier schedule experiment, not the corrected 300-medication comparison. In particular, joint_curriculum is a working compromise rather than the best schedule on every individual metric.

| Strategy | AUC | Prescription F1_t | Dose R2 |
| --- | --- | --- | --- |
| alternating | 0.8117 | 0.5610 | 0.2221 |
| class_then_reg_finetune | 0.8475 | 0.6066 | 0.2188 |
| class_then_reg_frozen | 0.7200 | 0.4689 | 0.2215 |
| class_then_reg_frozen_trunk | 0.8525 | 0.6131 | 0.1376 |
| joint | 0.8447 | 0.6025 | 0.2287 |
| joint_curriculum | 0.8490 | 0.6089 | 0.2034 |
| reg_then_class_finetune | 0.8412 | 0.5978 | 0.2320 |
| reg_then_class_frozen | 0.8524 | 0.6127 | -1.2531 |
| reg_then_class_frozen_trunk | 0.7188 | 0.4666 | 0.2236 |
| xgboost_baseline | 0.8600 | 0.6235 | 0.3223 |

## Provenance

See [manifest.json](../results/published/manifest.json) for source and output hashes and [the exported CSVs](../results/published/README.md) for full numerical precision and per-run values. No source NPZ files, patient rows, note text, predictions or weights are exported. Cross-seed standard deviations do not replace patient-level confidence intervals.
