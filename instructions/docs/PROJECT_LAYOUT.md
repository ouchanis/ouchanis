# Project layout (single repo)

## Data

| Path | Role |
|------|------|
| `pfe-dataset-main/iot_dataset_raw.csv` | Raw IoT flows. |
| `pfe-dataset-main/iot_dataset_clean.csv` | Cleaned CSV for all baselines and RL notebook. |
| `pfe-dataset-main/preprocess.py` | Regenerate clean CSV from raw. |
| `data/` | Optional local symlink/copy; see `data/README.md`. |

All `config.py` files and `logs/` scripts point at **`pfe-dataset-main/`** under the repo root.

## Baselines

| Path | Stack |
|------|--------|
| `src/` | sklearn + joblib; entry `main.py`. |
| `pfe-baseline-2-main/src/` | PyTorch LSTM; entry `main.py`. |

## Federated (HFL)

| Path | Role |
|------|------|
| `federated/` | **Smoke test:** `python -m federated` → `reports/federated/smoke_test.json`. FedAvg + partition helpers live here; see `federated/README.md`. |
| `experiments/template.yaml` | Copy for real runs when `run_training_loop` is implemented. |

## RL & future work

| Path | Role |
|------|------|
| `test_rl_env.ipynb` | Working DRL prototype (clear outputs before git push if large). |
| `drl/` | Refactor destination for env + SB3 training. |
| `security/` | TLS / encryption policy notes. |

## Reports

- `reports/` — RF pipeline JSON outputs.  
- `pfe-baseline-2-main/reports/` — LSTM outputs.

## Private / supervision

Files like `cursor_iot_malware_detection_project_re.md` or `MASTER THESIS TOPIC 1.pdf` are optional for students; consider removing or `.gitignore` before public release.
