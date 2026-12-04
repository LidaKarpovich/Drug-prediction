# Original notebooks

The main notebook files are synchronized verbatim with the author's home-folder copies. File checksums and source categories are recorded in [configs/notebook_sources.json](../configs/notebook_sources.json). Earlier versions remain in Git history.

| Notebook | Role |
|---|---|
| [Lab project.ipynb](../Lab%20project.ipynb) | Early neural classification/regression prototype using randomly generated inputs and targets |
| [Lab project 1.ipynb](../Lab%20project%201.ipynb) | Original first prototype snapshot |
| [Lab project 2.ipynb](../Lab%20project%202.ipynb) | Extended synthetic experiments with neural architectures, shared latent factors and tree baselines |
| [Lab project 3.ipynb](../Lab%20project%203.ipynb) | Original synthetic dose generators, seven training schedules, cross-validation, multi-seed summaries, Optuna studies and XGBoost comparison |
| [Lab project 2-2.ipynb](../Lab%20project%202-2.ipynb) | Previously published intermediate architecture-experiment snapshot |
| [Lab project 2-3.ipynb](../Lab%20project%202-3.ipynb) | Previously published additional architecture-experiment snapshot |

## Connection to the maintained scripts

`Lab project 3.ipynb` includes linear, interaction, quadratic, sine and tangent dose dependencies. Its original seven schedules are joint, joint curriculum, alternating tasks, classification-then-regression with freezing or fine-tuning, and the reverse order. The maintained `src/train_nn.py` additionally contains the two frozen-trunk controls, giving nine schedules in total.

`src/synth.py` implements the notebook's linear generator under `--structure notebook` and the later 100-medication shared/independent-latent experiments under `--structure shared` and `--structure indep`. The published long-tail result tables belong to those later script experiments; they should not be confused with the notebook's original five dose-dependency experiments.

See [PROTOCOL.md](PROTOCOL.md) for phase definitions and [RESULTS.md](RESULTS.md) for the exported numerical comparisons.

## Running and data scope

```bash
python -m pip install -r requirements-notebooks.txt
python -m jupyterlab
```

These are exploratory notebooks with saved experiment outputs, including interrupted trials or tracebacks from historical runs. They have not been presented as a freshly executed end-to-end benchmark. Model definitions can change between cells, so inspect the notebook's section order before running a study. The maintained scripts are the reproducible entry points for current experiments.

The final substantive code cell of `Lab project 3.ipynb` is an early MIMIC preprocessing implementation. It contains code only and has no saved clinical outputs or embedded patient records. Executing that cell requires separately authorized local PhysioNet data. The saved experiments and plots preceding it use synthetic data. Clinical source tables, prepared arrays, individual predictions and clinical model weights are not included.
