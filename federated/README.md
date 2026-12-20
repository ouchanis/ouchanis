# HFL Experiment Notes — IoT Malware Detection

The run commands are in the repository [README](../README.md). The notes below describe the earlier single-seed setup. `run_hfl_drl.py` defaults to one fog. The two-fog comparison is `scripts/baselines/run_fog_controls.py`. A skipped client uploads nothing that round.

## Objective

The goal of this component is to evaluate the effectiveness of Hierarchical Federated Learning (HFL) for malware detection in IoT environments under different data distribution conditions.

We simulate a realistic architecture:

IoT Devices → Edge (Clients) → Fog Node → Global Model

Each client corresponds to a device (identified by IP) with its own local traffic distribution.

---

## Dataset

- Source: TON_IoT Network Dataset
- Preprocessing:
  - Global clean dataset shared across all models
  - No global encoding or scaling (handled per model)
  - Partitioned by `src_ip` to simulate IoT devices

---

## Automated tests (IoT availability + HFL)

From the **repository root**, set `PYTHONPATH` to `.` so imports resolve:

```bash
# Windows PowerShell
$env:PYTHONPATH="."
python -m unittest discover -s federated/tests -p "test_*.py" -v

# bash
PYTHONPATH=. python -m unittest discover -s federated/tests -p "test_*.py" -v
```

- **`test_iot_profiles.py`** — fast, no dataset: profile round-robin, `p` ranges,
  reproducible `sample_active_clients`, zero-probability fallback.
- **`test_hfl_availability.py`** — report basename rules; **integration** cases
  call `run_training_loop` once (1 client, 1 round, CPU). If
  `pfe-dataset-main/iot_dataset_clean.csv` is missing, integration tests are
  **skipped** automatically.

On Kaggle or any machine with the clean CSV and dependencies installed, the
full discover run should stay **well under a minute** for the default settings
above.

---

## Verify the plumbing

Both from the **repository root**:

```bash
python -m federated
```

You should get **`reports/smoke_test.json`** with client counts, hierarchical toy FedAvg, and a **`costs`** block (timings + payload size estimates; optional RSS if `psutil` is installed).

```bash
python federated/scripts/run_hfl_training.py
```
You should get 3 reports json files for controlled, semi-controlled & realistic hfl in  **`federated/reports/`**

### Realistic-scenario improvement knobs

The realistic per-IP split is the hard setting: some clients are malicious-only,
some are benign-only, and the global model can drift toward whichever local
objective dominates the round. The following knobs are opt-in so the original
thesis baselines remain reproducible.

```bash
# LSTM/GRU: cap extreme per-client BCE pos_weight values
python federated/scripts/run_hfl_training.py --modes realistic \
  --local-model lstm --rounds 5 --seq-pos-weight-cap 0.25 4.0

# LSTM/GRU: personalize only the classifier head; FedAvg the recurrent encoder
python federated/scripts/run_hfl_training.py --modes realistic \
  --local-model gru --rounds 5 --personalized-head

# LSTM/GRU: combine both heterogeneity mitigations
python federated/scripts/run_hfl_training.py --modes realistic \
  --local-model lstm --rounds 5 --personalized-head --seq-pos-weight-cap 0.25 4.0

# LSTM/GRU: cluster clients by behavior and aggregate similar clients together
python federated/scripts/run_hfl_training.py --modes realistic \
  --local-model gru --rounds 5 --cluster-strategy profile

# LSTM/GRU: run the sequence length sweep (5, 10, 20, 30)
python federated/scripts/run_phase4_sequence_length_sweep.py --device auto

# Federated DRL: override reward shaping for the realistic DQN run
python federated/scripts/run_hfl_training.py --modes realistic \
  --local-model drl_dqn --rounds 3 --drl-local-timesteps 50000 \
  --drl-reward-fn 6 --drl-reward-fp 2 --drl-reward-observe 0.08

# Federated DQN: run reward/budget grid and compare FedAvg vs best local policy
python federated/scripts/run_phase4_federated_dqn_sweep.py --device auto
```

Report filenames encode the active improvement tags, e.g.
`_ph` for personalized heads, `_pwc0p25-4` for a `pos_weight` cap, and
`_clprofile` for profile-clustered FL, so improvement runs do not overwrite
the pinned baseline JSONs.

With **`--availability-profile=iot_realistic`**, omitting **`--rounds`** defaults to **20**
federated rounds (vs **5** for full participation) so sparse clients still
contribute enough updates; set **`--rounds N`** to match an older 5-round study
or to push longer on Kaggle (e.g. `--rounds 30`). Reports include **`_r<N>_k<K>`** in the filename (e.g. `..._avail_iot_seed42_r20_k3.json`):
**`r`** = federated rounds, **`k`** = minimum clients that train each round after
the IoT Bernoulli draw (default **3**; extras are chosen at random from inactives).
Use **`--min-active-clients 1`** for pure Bernoulli partial participation with no floor.

### Single fog (default)

**`n_fogs=1` is valid:** all clients report to **one** fog, then the cloud aggregates that fog (for one fog, the cloud step is trivial but still logged). This matches a simple “regional aggregator + cloud” story and is easier to reason about in the thesis.

## Experiment Modes

We define three levels of client distribution:

### 1. Controlled HFL (Sanity Check)

- Only clients with:
  - ≥ 50 positive samples
  - ≥ 50 negative samples
- Result:
  - Only 1 client selected
- Purpose:
  - Validate that the pipeline works correctly

---

### 2. Semi-Controlled HFL (Fair Federated Setup)

- Clients with:
  - ≥ 10 positive samples
  - ≥ 10 negative samples
- Result:
  - Small number of clients (2)
- Purpose:
  - Evaluate HFL under relatively balanced but still federated conditions

---

### 3. Realistic HFL (Non-IID IoT Setting)

- Includes:
  - Mixed clients
  - Malicious-only clients
  - Benign-only clients
- Filters applied:
  - Extremely degenerate clients (very few samples of one class) are limited
- Purpose:
  - Simulate real-world IoT environments where devices have highly skewed traffic

---

## Experimental Setup

- Model: Simple MLP (PyTorch)
- Training:
  - Local epochs: 2
  - Rounds: 5
  - Learning rate: 1e-4
- Aggregation:
  - Hierarchical:
    - Client → Fog (FedAvg)
    - Fog → Global
  - Weighted aggregation with sqrt(sample size) to reduce domination of large clients

---

## Final Model Comparison

| Model | Setup | Macro F1 | Weighted F1 |
|------|------|---------:|------------:|
| Random Forest | Centralized | ~0.9969 | ~0.9954 |
| LSTM | Centralized (device-sequence split) | ~0.9223 | use test F1 = 0.9223 |
| HFL (Controlled) | 1 client | 0.9492 | 0.9492 |
| HFL (Semi-Controlled) | 2 clients | 0.9366 | 0.9434 |
| HFL (Realistic) | 8 clients | 0.8102 | 0.9404 |

The experimental results highlight a critical challenge in distributed IoT security systems.

While centralized models such as Random Forest and LSTM achieve near-perfect performance, the transition to a federated setting introduces significant complexity due to data heterogeneity.

In the controlled HFL setting, performance remains high; however, this configuration involves only a single client and therefore does not represent a true federated scenario.

In contrast, the realistic HFL setting demonstrates that:
- IoT devices exhibit highly non-IID behavior
- Some devices generate exclusively malicious or benign traffic
- The global model must learn across conflicting distributions

This leads to a noticeable drop in performance compared to centralized models.

Nevertheless, the realistic HFL setup still achieves strong performance (F1 ≈ 0.76), demonstrating that hierarchical federated learning remains a viable and scalable solution for distributed malware detection.

These findings justify the need for more adaptive approaches, such as Deep Reinforcement Learning, to dynamically handle heterogeneous IoT environments.

---

## Key Observations

### 1. Controlled Setup is Misleading
- High performance (F1 ≈ 0.95)
- But only one client → not real federated learning

---

### 2. Semi-Controlled Reveals Instability
- Even with only 2 clients, performance drops significantly
- Indicates sensitivity to distribution differences

---

### 3. Realistic Setting is the Most Important

- Represents real IoT scenario:
  - Devices may be:
    - fully benign
    - fully malicious
    - highly imbalanced

- Observed:
  - Macro F1 ≈ 0.81
  - Weighted F1 ≈ 0.94

- Interpretation:
  - HFL is effective but impacted by non-IID data
  - Global model struggles to generalize across highly heterogeneous clients

---

## Communication & System Cost

From logs:
- Per-round payload:
  - Client → Fog: ~112 KB total
  - Fog → Cloud: ~14 KB
- Runtime:
  - ~6–7 seconds for full training (5 rounds)

This demonstrates that HFL is computationally feasible for simulated IoT environments.

---

## Conclusion

- HFL is a viable approach for distributed IoT malware detection
- However:
  - Performance degrades under non-IID client distributions
- The realistic experiment highlights the core challenge:
  
  → Learning a global model across highly heterogeneous IoT devices

This sets the foundation for future improvements (e.g., DRL-based adaptive detection).
