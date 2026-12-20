# Phase 4 — Federated LSTM and Federated DRL (Kaggle T4)

Auditable record of the two HFL runs executed on Kaggle GPU. The full
JSON reports live under `federated/reports/` on the Kaggle session
(`training_loop_realistic_lm_lstm_seed42_r5.json` and
`training_loop_realistic_lm_drl_dqn_seed42_r3.json`); only the global
test summaries are reproduced here for thesis / slide use.

All runs use the **realistic** non-IID partition (8 clients, per-IP),
seed 42, FedAvg aggregator (mu = 0.0), full participation
(`min_active_clients = 1`). Hardware: Tesla T4 (Kaggle).

---

## 1. Federated LSTM — supervised (BCE)

Command::

    python federated/scripts/run_hfl_training.py \
        --local-model lstm --seq-len 10 --modes realistic

| Setting | Value |
|---|---|
| Local model | LSTM (per-device sliding-window sequences) |
| Window length | 10 |
| Rounds | 5 |
| Local epochs | 2 |
| Learning rate | 1e-4 |
| Batch size | 128 |
| Selected clients | 8 |
| Feature dim | 14 |

### Final global test summary

| Metric | Value |
|---|---:|
| Macro accuracy | **0.6684** |
| Macro F1 | **0.7002** |
| Weighted accuracy | 0.5619 |
| Weighted F1 | 0.6111 |

Source: `federated/reports/training_loop_realistic_lm_lstm_seed42_r5.json`.

---

## 2. Federated DRL — DQN, FedAvg on policy weights

Command::

    python federated/scripts/run_hfl_training.py \
        --local-model drl_dqn --aggregator fedavg \
        --modes realistic --rounds 3 --drl-local-timesteps 50000

| Setting | Value |
|---|---|
| Local algo | DQN (Stable-Baselines3) |
| Local env | gateway sequential IDS (W=10, 3 actions) |
| Local timesteps / round | 50 000 |
| Rounds | 3 |
| Selected clients | 8 |
| Feature dim | 11 (gateway feature subset) |

### Final global test summary

| Metric | Value |
|---|---:|
| Macro accuracy | 0.7500 |
| Macro F1 | **0.7496** |
| Weighted accuracy | **0.8286** |
| Weighted F1 | **0.8281** |

Source: `federated/reports/training_loop_realistic_lm_drl_dqn_seed42_r3.json`.

---

## 3. Cost-of-federation comparison (same data, seed 42, realistic mode)

| Track | Local model | Acc | Macro F1 | Weighted F1 | Notes |
|---|---|---:|---:|---:|---|
| Centralized | Random Forest | 0.995 | — | 0.996 (binary F1) | static upper bound |
| Centralized | LSTM (sliding window) | 0.976 | — | 0.936 (binary F1) | static, no Observe |
| Centralized | DRL DQN (1 M steps) | 0.906 | 0.899 (≈) | 0.899 | Observe + cost-aware |
| **HFL FedAvg** | **MLP** | 0.787 (macro) | **0.809** | **0.940** | non-IID baseline |
| **HFL FedAvg** | **LSTM** | 0.668 (macro) | **0.700** | 0.611 | weighted F1 hurt by class skew |
| **HFL FedAvg** | **DRL DQN** | 0.750 (macro) | **0.750** | **0.828** | policy-weight FedAvg |

### Reading

- **MLP** is still the strongest *supervised* federated trainer on TON-IoT
  realistic non-IID (macro F1 0.81); LSTM drops because the per-device
  sliding-window sequences shrink the effective sample count seen by each
  active client per round.
- **Weighted F1** reverses the ranking for DRL: the DQN policy after
  FedAvg classifies the majority class more reliably than the supervised
  LSTM (0.83 vs 0.61), even though their macro F1 are close (0.75 vs 0.70).
  This is the cost-aware-vs-static contrast the thesis argues for.
- DQN macro F1 in the federated regime (~0.75) is below the centralized
  upper bound (~0.90), as expected — the gap is the **cost of
  federation** under non-IID partitions.

### Honest gaps

- A2C and PPO federated runs were not re-executed; the chapter still
  carries the earlier approximate numbers (≈0.74 and ≈0.62 macro F1).
- No GRU model exists in the federated codebase. Adding it is a small
  copy-and-swap of `federated/models/lstm.py`; results would be expected
  in the same range as LSTM under the same regime.
- Single seed (42). Multi-seed reporting for the federated LSTM and
  federated DQN runs is left to the next pass.
