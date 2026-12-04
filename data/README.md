# Local data

The public repository contains code and aggregate experiment metrics. Clinical source tables, patient-level feature arrays, note text, predictions, and trained clinical models remain local.

Obtain each dataset through its official access process:

| Dataset | Version | Official source |
|---|---|---|
| MIMIC-IV | 3.1 | https://physionet.org/content/mimiciv/3.1/ |
| MIMIC-IV-ED | 2.2 | https://physionet.org/content/mimic-iv-ed/2.2/ |
| MIMIC-IV-Note | 2.2 | https://physionet.org/content/mimic-iv-note/2.2/ |
| eICU-CRD | 2.0 | https://physionet.org/content/eicu-crd/2.0/ |

The current preprocessing scripts expect downloaded tables below:

```text
~/physionet.org/files/
  mimiciv/3.1/hosp/
  mimic-iv-ed/2.2/ed/
  mimic-iv-note/2.2/note/
  eicu-crd/2.0/
```

The MIMIC preprocessing cache is stored in `~/mimic_cache`. Generated project datasets go in this `data/` directory and are ignored by Git. Synthetic data is generated locally by `src/synth.py`.

PhysioNet's MIMIC-IV page explicitly asks that derived datasets and models be treated as sensitive and shared through the appropriate controlled-access process. Follow the source dataset's agreement when sharing such artifacts. Aggregate evaluation tables in this repository contain no individual patient records or predictions.
