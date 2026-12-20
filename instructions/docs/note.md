# Student quick start

**Full pipeline diagram, change summary, and continuation checklist:** see **`workflow.txt`** at the repository root.

## Setup

```bash
cd SEC_DT_MALWARE_DETECTION
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Linux/macOS
pip install -r requirements.txt
```

## Dataset

- **`pfe-dataset-main/iot_dataset_clean.csv`** — used by all tracks.
- Raw: **`pfe-dataset-main/iot_dataset_raw.csv`**, regenerate with **`pfe-dataset-main/preprocess.py`**.

## Tabular baseline (RF pipeline)

```bash
cd src
python main.py
```

Outputs: `../model/`, `../reports/`.

## LSTM baseline

```bash
cd pfe-baseline-2-main/src
python main.py
```

## DRL notebook

Open **`test_rl_env.ipynb`** with **working directory = repository root** (so `pfe-dataset-main/...` resolves). Install SB3 when needed (see notebook cell 1).

## Federated learning (HFL) — start here

1. From **repository root**:

```bash
python -m federated
```

Default is **one fog** (`n_fogs=1`): still valid HFL (clients → fog → cloud). Use `python scripts/run_hfl_smoke.py --n-fogs 2` to compare. **`reports/federated/smoke_test.json`** includes **`costs`** (timings, payload size estimates; optional memory with `psutil`).

2. Read **`federated/README.md`** and **`federated/monitoring/README.md`** for the implementation checklist and how to interpret operation costs.
3. Copy **`experiments/template.yaml`** when you add a real training run.
4. **Always** use **`federated.paths`** (`CLEAN_CSV`, `REPO_ROOT`) for paths in new Python code.

## Other docs

| Doc | Content |
|-----|---------|
| `docs/ARCHITECTURE.md` | Client → fog → cloud vision |
| `docs/PROJECT_LAYOUT.md` | Full repo map |
| `contracts/dataset_schema.md` | Column contracts |

## Repo map

| Path | What |
|------|------|
| `src/` | RF + diagnostics |
| `pfe-baseline-2-main/` | LSTM |
| `pfe-dataset-main/` | Data |
| `federated/` | HFL (smoke test + FedAvg + partition helpers) |
| `drl/` | RL env + training (to implement) |
| `security/` | Transport / crypto notes |
