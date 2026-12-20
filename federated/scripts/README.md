
1. Smoke Test (from root path):

```bash
python -m federated
```

2. Training (from root path):
```bash
python federated/scripts/run_hfl_training.py
```

3. DRL reward sweep (from root path):
```bash
python federated/scripts/run_drl_sweep.py --timesteps 5000 --algos DQN --metrics-eval-episodes 10
python federated/scripts/run_drl_sweep.py --timesteps 25000 --algos DQN,PPO,A2C --metrics-eval-episodes 20 --tag thesis
```

4. Summarize DRL reports (from root path):
```bash
python federated/scripts/summarize_drl_reports.py --glob "drl_gateway_after_hfl_sweep_*.json"
```

5. Centralized RandomForest baseline (aligned device split):
```bash
python federated/scripts/run_rf_baseline.py --mode realistic --max-clients 8 --min-flows 300 --tag thesis
```

6. Phase 1 long DRL run (one algo, many timesteps):
```bash
python federated/scripts/run_drl_longrun.py --algo PPO --timesteps 1000000 --fp 4 --fn 1 --obs 0.1 --tag phase1_final
```

7. Phase 4 sequence length sweep:
```bash
python federated/scripts/run_phase4_sequence_length_sweep.py --device auto
python federated/scripts/run_phase4_sequence_length_sweep.py --personalized-head --seq-pos-weight-cap 0.25 4.0 --cluster-strategy profile
```

8. Phase 4 federated DQN improvement sweep:
```bash
python federated/scripts/run_phase4_federated_dqn_sweep.py --device auto
python federated/scripts/run_phase4_federated_dqn_sweep.py --rounds-grid 3 --timesteps-grid 5000 --drl-eval-episodes 3
```

9. Per-client traffic distribution stats (defense talking point — explains *why* personalized head helps some clients more than others):
```bash
python federated/scripts/run_client_traffic_stats.py --mode realistic --max-clients 8
# every partitioned src_ip instead of the trained 8-client cohort:
python federated/scripts/run_client_traffic_stats.py --all-clients --show-table
```

Outputs (re-uses the **exact** partition / selection contract of `run_hfl_training.py`, so rows map row-for-row onto the clients that produced the `training_loop_*.json` reports):
- `reports/phase4/client_traffic_stats.csv` — flat per-client table (label balance, train/val/test split sizes, top-K attack-type fractions, mean/median traffic volume per flow, dominant protocol).
- `reports/phase4/client_traffic_stats.md` — sorted Markdown table + cohort summary, ready to paste into a slide or email.
- `reports/phase4/client_traffic_stats.json` — same payload as structured data plus the cohort summary.
- `reports/phase4/client_traffic_stats__*.png` — three quick bar charts (flows per client, malicious rate per client, stacked class balance per client).

10. Thesis baseline matrix from the baseline table:
```bash
python federated/scripts/run_thesis_baseline_matrix.py --device auto

# Faster smoke run before spending GPU time:
python federated/scripts/run_thesis_baseline_matrix.py --device cpu --rounds-supervised 1 --rounds-drl 1 --drl-local-timesteps 1000 --drl-eval-episodes 2
```

Outputs:
- `reports/phase4/thesis_baseline_matrix_summary.json`
- `reports/phase4/thesis_baseline_matrix_summary.md`

The matrix includes HFL without DRL, LSTM, GRU, local-only DQN, FedAvg+DQN, and final clustered HFL+DQN. All rows report accuracy, precision, recall, F1, specificity, FPR, FNR, balanced accuracy, MCC, and confusion totals where available.

For one **standalone script per approach** (Centralized RF, Centralized DRL, Local-only DRL, FedAvg + DRL, Standard HFL, HFL + DRL — the main approach with the new heterogeneity fixes for the realistic per-IP cohort), see `federated/scripts/baselines/`. Each row of the baseline-table screenshot maps onto one script there:

```bash
# Run every approach back-to-back and aggregate headlines:
python federated/scripts/baselines/run_all.py --device auto --tag thesis

# Or run a specific row, e.g. the main approach with all heterogeneity fixes:
python federated/scripts/baselines/run_hfl_drl.py --device auto --tag thesis
```

11. IoT realistic availability study:
```bash
python federated/scripts/run_iot_availability_study.py --seeds 42 --rounds 2 --min-active-clients 1
```

## Running on Kaggle (or any ephemeral GPU notebook)

The training scripts are built so a killed kernel can't erase your run, but
two flags really matter on Kaggle:

### 1. Survive a killed kernel — `partial=true` JSONs

Every sweep (`run_thesis_baseline_matrix.py`, the four `run_phase4_*.py`
scripts, `run_hfl_sweep.py`, `run_iot_availability_study.py`) now rewrites
its `reports/phase4/*_summary.{json,md}` after **every row**, with a
`"partial": true` flag. If Kaggle pulls the plug at row 7 of 10, rows 1–7
are already on disk — just download the JSON.

In addition, `run_training_loop` (the inner HFL loop) prints

- one headline line per FL round (`mean_val_f1`, `mean_train_loss`,
  `active=k/N`), and
- a 5-line final test-summary block with macro / weighted / micro F1 and
  the confusion totals,

**before** the JSON write. Even if the working dir is wiped before
download, the numbers stay in the Kaggle notebook log. All prints use
`flush=True` because Kaggle aggressively buffers stdout.

### 2. Trade reproducibility for cuDNN speed — `FL_DETERMINISTIC=0`

By default the training loop pins cuDNN to deterministic mode so two
re-runs with the same seed produce identical weights. This is the right
default for thesis numbers, but on a Kaggle T4 it disables the cuDNN
autotuner and the TF32 fast path, which **measurably slows LSTM / GRU
training**. If you only care about wall-clock, set:

```bash
export FL_DETERMINISTIC=0   # bash / Kaggle notebook cell
$env:FL_DETERMINISTIC = "0" # PowerShell
```

The run stays seed-reproducible (same init, same data order) but cuDNN
picks the fastest kernel at run time. You'll see one log line on startup:
`[hfl] FL_DETERMINISTIC=0: cuDNN autotune ON, benchmark=True (...)`.

### 3. GPU usage — what to actually expect

If you see "CPU at 110%, GPU at 30%" on Kaggle, that is **not** a bug for
this project — it's the model shape:

- **MLP rows** (14 features, 64 hidden, batch 128): the GPU kernel for one
  step takes microseconds. Python-side overhead dominates and the GPU sits
  idle waiting for the next batch. MLP rows are often **faster on CPU**
  than on GPU; `--device auto` will still pick GPU when available, but
  don't expect 90% util.
- **LSTM / GRU rows**: these *do* benefit from a GPU, but only with
  `FL_DETERMINISTIC=0` (see above). Without it the cuDNN deterministic
  codepath is single-stream and roughly half-speed.
- **DRL rows (DQN / PPO / A2C with `MlpPolicy`)**: the bottleneck is the
  Python `IoTEnv` step loop, not the policy network. SB3 with
  `MlpPolicy` is usually **CPU-faster** for small action / obs spaces.
  GPU at 30% is the best you'll get without a vectorized env. To go
  faster, lower `--drl-local-timesteps` (default lowered to 20k in the
  thesis matrix, was 50k).

### 4. Disable the SB3 progress bar

The SB3 native progress bar is on by default (uses `tqdm` + `rich`). It
prints fine in Kaggle but if you're hitting log-spam limits, disable it:

```bash
export FL_DRL_PROGRESS_BAR=0
```

### 5. Recommended Kaggle command for a defense-grade matrix run

```bash
export FL_DETERMINISTIC=0
python federated/scripts/run_thesis_baseline_matrix.py \
    --device auto \
    --rounds-supervised 3 \
    --rounds-drl 2 \
    --drl-local-timesteps 20000 \
    --drl-eval-episodes 8
```

Expected wall-clock on a Kaggle T4: ~25–40 min for the full matrix (was
~60–90 min before these defaults). For the final defense numbers bump
`--drl-local-timesteps 50000` and `--rounds-drl 3`.
