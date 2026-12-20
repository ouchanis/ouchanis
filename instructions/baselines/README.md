# Baselines (reference)

This folder is a **pointer**, not a second copy of the code.

| Baseline | Code location |
|----------|----------------|
| Tabular (Dummy, LR, Tree, **RF**) | `../src/` |
| **LSTM** sequences | `../pfe-baseline-2-main/src/` |
| **Dataset** | `../pfe-dataset-main/` |

All baselines read **`../pfe-dataset-main/iot_dataset_clean.csv`** via `config.py`.

Do **not** move `pfe-dataset-main` under `baselines/` — it is shared by FL and DRL as well.
