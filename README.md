# Malware detection with federated deep reinforcement learning

IoT malware detection on TON_IoT network flows. A gateway reads a short window of flows and chooses Benign, Malicious, or Observe. The same gateway is trained as a pooled classical model, as one centralized deep reinforcement learning (DRL) policy, and with hierarchical federated learning: clients, fog nodes, then a cloud average.

A client is one source IP address. A client that misses a round is skipped and uploads nothing that round.

## Setup

Python 3.10 or newer. From the repository root:

```bash
python -m venv .venv
pip install -r requirements.txt
```

The cleaned flows are `pfe-dataset-main/iot_dataset_clean.csv`.

```bash
python -m unittest discover -s federated/tests -p "test_*.py" -v
```

Use `--device cuda` when a GPU is available. The default on the sweep scripts is `cpu`. `run_all.py` uses `--device auto`.

## What the code trains

| Run | Script | What it does |
|-----|--------|----------------|
| Random forest | `federated/scripts/baselines/run_centralized_rf.py` | One model on the pooled rows. |
| Centralized DRL | `federated/scripts/run_centralized_drl_notebook.py` | One DQN, A2C, and PPO policy on the pooled gateway. |
| FedAvg + DRL | `federated/scripts/baselines/run_fedavg_drl.py` | Average policy weights. No clustering and no row copy. |
| Hierarchical DRL | `federated/scripts/baselines/run_hfl_drl.py` | Fog, then cloud. Profile clustering, and an optional copy of other clients' rows inside the same fog. Defaults to one fog. |
| Supervised HFL | `federated/scripts/baselines/run_standard_hfl.py` | MLP, LSTM, or GRU. Local training is counted in epochs. |
| All of the above | `federated/scripts/baselines/run_all.py` | The comparison matrix. |
| Label skew | `federated/scripts/baselines/run_kappa_sweep.py` | Keeps the eight realistic clients fixed and collapses mixed clients to their majority label. |
| FedProx | `federated/scripts/baselines/run_fedprox_drl_sweep.py` | Client-side penalty toward the broadcast policy. The cloud average stays FedAvg. |
| Two fogs | `federated/scripts/baselines/run_fog_controls.py` | One detector trained on each fog's own rows, and a two-fog hierarchical run with the row copy off. Five clients, two fogs. |

M1 changes which clients are selected. M2 changes which parameter vectors are averaged. M3 copies another client's rows into the focal training buffer inside the same fog.

## Full runs

`--revision-protocol` selects the full schedule:

- seeds `0, 1, 2, 3, 42`
- 30 federated rounds
- 50,000 DRL environment steps per client per round
- 1,000,000 environment steps for centralized DQN, A2C, and PPO
- supervised budgets stay in epochs

Reports write a 95% Student-t interval and the raw values. New runs write new files under `reports/baselines/`. A full `run_all.py` writes `revision_run_all_*` and leaves `all_approaches_summary.json` untouched.

```bash
python federated/scripts/run_centralized_drl_notebook.py --revision-protocol --device auto
python federated/scripts/baselines/run_all.py --revision-protocol --device auto
python federated/scripts/baselines/run_kappa_sweep.py --execute --revision-protocol --device auto
python federated/scripts/baselines/run_fedprox_drl_sweep.py --execute --revision-protocol --device auto
python federated/scripts/baselines/run_fog_controls.py --execute --revision-protocol --device auto
```

The three sweep scripts write a plan and do not train until `--execute`. `--rounds`, `--seeds`, and `--drl-local-timesteps` still override the full schedule. A short check, before the full schedule, is one seed and a few hundred steps:

```bash
python federated/scripts/baselines/run_fedavg_drl.py --revision-protocol --rounds 2 --seeds 0 --drl-local-timesteps 256 --drl-eval-episodes 1 --drl-max-steps-episode 40 --tag check --device cpu
```

Per-script flags are in [`federated/scripts/baselines/README.md`](federated/scripts/baselines/README.md).

## Running everything on a VM

[`vm/README.md`](vm/README.md) runs the whole revision schedule unattended
(Windows or Linux): jobs in parallel, resumable after a stop or a reboot,
results copied to OneDrive (on the VM: `C:\Users\1933358\OneDrive - Cesi\Bureau\Malware-Detection-FL-DRL-IoT-DT-results`)
after each job and every 10 minutes, and LaTeX
tables and TikZ figures rebuilt from whatever has finished.

```powershell
powershell -ExecutionPolicy Bypass -File vm\setup.ps1
powershell -ExecutionPolicy Bypass -File vm\run.ps1 -Campaign smoke -Schedule smoke -Foreground
powershell -ExecutionPolicy Bypass -File vm\run.ps1 -Campaign revision -Schedule revision
```

## Layout

| Path | Contents |
|------|----------|
| `pfe-dataset-main/` | Cleaned TON_IoT flows. |
| `pfe-baseline-1-main/` | Tabular baselines, including random forest. |
| `pfe-baseline-2-main/` | LSTM sequence baseline. |
| `federated/` | Gateway, FedAvg, FedProx, and fog and cloud orchestration. |
| `federated/scripts/baselines/` | One script per comparison. |
| `drl/` | Earlier notebook environment. The gateway used by the scripts above is `federated/drl_gateway/`. |
"# ouchanis" 
