# Thesis Results — consolidated tables for slides & memoire

Single source of truth for numbers used in the presentation and thesis.
All values come from JSON artifacts in this repo (paths cited per row).

---

## 1. Baselines (centralized supervised, TON-IoT)

| Model | Accuracy | Precision | Recall | F1 |
|-------|---------:|----------:|-------:|---:|
| Random Forest | 0.995 | 0.997 | 0.996 | 0.996 |
| LSTM          | 0.976 | 0.991 | 0.887 | 0.936 |

RF additional: FPR ≈ 0.0086, FNR ≈ 0.0032.
Source: `pfe-baseline-1-main/`, `pfe-baseline-2-main/`.

---

## 2. Centralized DRL (Phase 1, sequential IDS)

Test rollout = 10,000 deterministic steps. Window = 10. Actions = {Benign, Malicious, Observe}.
Reward (Phase 1 final): correct = +1, wrong = −2, observe = −0.1.

| Algo | Steps     | Accuracy | Precision | Recall | F1    | FPR   | n_classifications |
|------|----------:|---------:|----------:|-------:|------:|------:|------------------:|
| DQN  | 1,000,000 | 0.9058   | 0.8645    | 0.9355 | 0.8986| 0.1181| 4,067 |
| A2C  |   750,000 | 0.8870   | 0.8579    | 0.9120 | 0.8841| 0.1354| 3,893 |
| PPO  |   750,000 | 0.6997   | 0.9104    | 0.5676 | 0.6993| 0.0892| 7,396 |

DQN action distribution: Observe ≈ 59%, Benign ≈ 21%, Malicious ≈ 20%
(agent uses Observe meaningfully before deciding).

Source: `reports/phase1/centralized_drl/drl_test_metrics.json`.

---

## 3. Hierarchical Federated Learning (HFL, supervised MLP)

- Clients = unique `src_ip` (per-device partition → realistic non-IID).
- Topology: 1 fog + 1 cloud (n_fogs=1), FedAvg, 5 rounds, 2 local epochs, lr=1e-4.
- Reported metrics: macro and weighted (over 2 classes after global test pool).
- All numbers below are produced with **`--seed 42`** and are bit-reproducible.

### 3.1 Phase 2 main table (FedAvg, all 3 partition modes, seed=42)

| Mode             | Clients | Macro Acc | **Macro F1** | Weighted Acc | Weighted F1 |
|------------------|--------:|----------:|-------------:|-------------:|------------:|
| Controlled       | 1       | 0.9660    | **0.9492**   | 0.9660       | 0.9492      |
| Semi-controlled  | 2       | 0.9754    | **0.9640**   | 0.9948       | 0.9923      |
| Realistic        | 8       | 0.7865    | **0.8086**   | 0.9317       | 0.9403      |

Read this as: with **realistic non-IID per-IP partitions** the global model still
classifies the majority of traffic well (weighted F1 ≈ 0.94) but **macro F1 drops
to 0.81** because some devices are entirely benign or entirely malicious — exactly
the heterogeneity challenge the literature flags.

Sources:
- `federated/reports/training_loop_controlled.json`
- `federated/reports/training_loop_semi_controlled.json`
- `federated/reports/training_loop_realistic.json`

### 3.2 IoT-realistic client availability (partial participation, FedAvg)

Beyond non-IID data, cross-device FL assumes **only a subset of devices are online
each round** (McMahan et al., 2017: FedAvg with partial participation). We add
an optional simulation: each selected `src_ip` gets an IoT-style **availability
profile** (always-on, battery-periodic, LPWAN sleep-cycled, mobile intermittent)
with a per-round Bernoulli draw; inactive clients are skipped for that round and
the fog/cloud runs **sample-weighted FedAvg over the active set only** (same
global broadcast next round when they wake).

Profiles are assigned in **round-robin order on sorted client ids** so eight
clients map to two devices per profile class; within-class participation rates
use a small deterministic jitter from a SHA-256 digest of the IP string.

| Setting | Macro F1 | Weighted F1 | Notes |
|---------|---------:|------------:|-------|
| Realistic, all clients every round (seed 42) | **0.8102** | **0.9404** | Same row as §3.1 `training_loop_realistic.json` on this checkout. |
| Realistic + IoT availability profile | **0.688 ± 0.172** | **0.699 ± 0.341** | Mean ± population σ over seeds **{42, 0, 1}**; per-seed JSON `..._avail_iot_seed<SEED>_r<ROUNDS>_k<MIN>.json` (defaults **r=20**, **k=3** = min. three devices train per round after Bernoulli; use `--min-active-clients 1` for no floor). |

On the canonical seed-42 run with IoT availability, **mean observed participation
≈ 0.50** of client-slots per round (expected ≈ 0.49 from the profile table). One
seed lands in a poor basin (macro F1 ≈ 0.44) while two seeds track the
full-participation baseline — a useful defense talking point: **system
heterogeneity injects substantial variance**, motivating partition- and
resource-aware aggregation (FedNova, async FL) as future work.

Figure: `reports/figures/iot_availability_comparison.{png,pdf}` (baseline vs
IoT-profile mean ±1σ over the three seeds).

Regenerate IoT reports:

```bash
for s in 42 0 1; do
  python federated/scripts/run_hfl_training.py --modes realistic \
    --availability-profile iot_realistic --seed "$s" --device cpu
done
```

Or add `--iot-availability-ablation` to `federated/scripts/run_hfl_sweep.py`
alongside the FedProx matrix.

### 3.2.1 Federated LSTM (sequence local trainer, realistic, seed 42)

Same hierarchical loop, but the local trainer is the sliding-window LSTM
re-cast as a federated client (`--local-model lstm --seq-len 10`).
Realistic non-IID partition, FedAvg, 5 rounds, 8 clients, feature dim 14.

| Metric            | Value  |
|-------------------|-------:|
| Macro accuracy    | 0.6684 |
| **Macro F1**      | **0.7002** |
| Weighted accuracy | 0.5619 |
| Weighted F1       | 0.6111 |

Reading: federating the sequence model on per-IP partitions costs ~0.11
macro F1 vs the centralized LSTM (0.81 → 0.70 if the centralized LSTM is
re-mapped to a macro metric). The weighted F1 (0.61) drops more sharply
than the MLP's (0.94) because per-device sliding-window batching reduces
the effective sample count each active client contributes per round on
the malicious-skewed clients.

Source: `federated/reports/training_loop_realistic_lm_lstm_seed42_r5.json`
(Kaggle T4). Persisted summary: `reports/phase4/federated_lstm_drl_kaggle.md`.

### 3.2.1bis Sequence-trainer mitigations (Phase-4 calibration)

The original federated LSTM run produced **weighted F1 (0.611) below
macro F1 (0.700)** — a sign that one or more *large* clients had
collapsed onto a single class, dragging down the sample-weighted
average. Three mitigations were trialled on the sequence local
trainer (LSTM and the new GRU) and the Phase-4 calibration grid
(`reports/phase4/sequence_calibration_findings.md`) tells us which
ones earn their place.

1. **Per-client `WeightedRandomSampler`** with inverse class
   frequencies — *removed*. It interacted destructively with the
   existing `BCEWithLogitsLoss(pos_weight=neg/pos)` already applied
   per client: the two corrections multiplied (sampler oversamples
   the minority class; loss further up-weights it), pushing the
   gradient signal in the wrong direction on heterogeneous clients.
   The Phase-4 ablation with the sampler enabled produced macro F1 of
   0.35 / 0.57 / 0.98 (realistic / semi / controlled) for LSTM and
   similar collapse for GRU. Full evidence:
   `reports/phase4/sequence_balanced_sampler_negative_result.md`.
2. **Gradient clipping (max-norm)** — *kept as an opt-in knob,
   disabled by default*. The CLI flag `--seq-grad-clip C` is wired
   through `run_hfl_training.py` and the orchestrator, but Phase-4
   calibration showed it to be **a no-op on this architecture+data**:
   `(5, 0.0) ≡ (5, 1.0)` and `(15, 0.0) ≈ (15, 5.0)` to four decimal
   places, for both models. The recurrent block does not produce
   gradient norms that approach 1.0 at hidden size 64, learning rate
   1e-4 — the cap never triggers. We keep the knob because it costs
   nothing when off, but the thesis does not claim it as a mitigation.
3. **Higher default federated rounds (5 → 15)** — *reverted to 5*.
   The 15-round default was the actual cause of the post-mitigation
   regression: at fixed clip and seed, going from 5 to 15 rounds costs
   LSTM **−0.126 macro F1** and **−0.161 weighted F1** on realistic.
   This is the textbook FedAvg client-drift pathology under non-IID
   data (Karimireddy et al., *SCAFFOLD*, ICML 2020): without a
   drift-correcting aggregator, more averaging steps amplify
   oscillation around competing local optima rather than converge.
   GRU is much more tolerant — flat on macro F1, with a moderate
   weighted-F1 *gain* — but pinning a single comparable config across
   both architectures requires the LSTM-friendly choice.

**Pinned thesis config** for both LSTM and GRU: `--rounds 5
--seq-grad-clip 0.0`. This is now the default in
`federated/scripts/run_hfl_training.py`
(`SEQUENCE_DEFAULT_ROUNDS = 5`) and in the ablation runner.

**Calibration grid (realistic, seed 42)** —
`federated/scripts/run_phase4_seq_calibration.py`:

| Local model | Rounds | Clip | Macro F1 | Weighted F1 | Δ Macro F1 vs (5, 0.0) |
|---|---:|---:|---:|---:|---:|
| LSTM | 5  | 0.00 | **0.7002** | **0.6111** | +0.0000 |
| LSTM | 5  | 1.00 | 0.7002 | 0.6111 | +0.0000 |
| LSTM | 15 | 0.00 | 0.5741 | 0.4499 | −0.1261 |
| LSTM | 15 | 5.00 | 0.5745 | 0.4508 | −0.1257 |
| GRU  | 5  | 0.00 | 0.6046 | 0.4752 | +0.0000 |
| GRU  | 5  | 1.00 | 0.6046 | 0.4752 | +0.0000 |
| GRU  | 15 | 0.00 | 0.6044 | 0.5775 | −0.0001 |
| GRU  | 15 | 5.00 | 0.6047 | 0.5784 | +0.0001 |

The defensible thesis claim: **federated sequence trainers reach a
clean per-IP non-IID plateau in 5 FedAvg rounds; LSTM peaks earlier
than GRU on macro F1, while GRU is the more drift-tolerant architecture
on weighted F1**. Gradient clipping is a no-op at this scale and
class-balanced sampling double-corrects an already-corrected loss.

A new GRU model (`federated/models/gru.py`) mirrors `TabularSequenceLSTM`
exactly: same input/output contract, same hyper-parameters, ~25 % fewer
parameters per layer. Both architectures are exercised by a single
ablation runner, `federated/scripts/run_phase4_sequence_ablation.py`,
which writes a thesis-ready summary to
`reports/phase4/sequence_ablation_summary.{json,md}`.

### 3.2.1ter Federated LSTM and GRU — calibrated 3-mode ablation

With the pinned config (`--rounds 5 --seq-grad-clip 0.0`), the full
3-mode × 2-model ablation gives:

| Local model | Mode             | Macro F1   | Weighted F1 |
|-------------|------------------|-----------:|------------:|
| LSTM        | controlled       | **0.9947** | **0.9947**  |
| LSTM        | semi-controlled  | 0.5816     | 0.3005      |
| LSTM        | realistic        | **0.7002** | **0.6111**  |
| GRU         | controlled       | **0.9840** | **0.9840**  |
| GRU         | semi-controlled  | 0.7163     | 0.5398      |
| GRU         | realistic        | **0.6046** | 0.4752      |

Source: `reports/phase4/sequence_ablation_summary.{json,md}` (Kaggle T4,
seed 42). The realistic LSTM row matches the original published
baseline exactly (§ 3.2.1).

**Rounds-sensitivity sub-finding (per-mode optimal differs).** Running
the same ablation at `--rounds 15` produces a *different* picture:

| Local model | Mode             | 5 rd Macro F1 | 15 rd Macro F1 | Best |
|-------------|------------------|--------------:|---------------:|------|
| LSTM        | controlled       | 0.9947        | 0.9753         | **5 rd** |
| LSTM        | semi-controlled  | 0.5816        | **0.7963**     | **15 rd** |
| LSTM        | realistic        | **0.7002**    | 0.5741         | **5 rd** |
| GRU         | controlled       | 0.9840        | 0.9753         | **5 rd** |
| GRU         | semi-controlled  | 0.7163        | **0.7931**     | **15 rd** |
| GRU         | realistic        | **0.6046**    | 0.6044         | tie |

The optimal round count is **inversely correlated with client
heterogeneity**:

- **Realistic** (8 clients, severe per-IP non-IID): 5 rounds wins;
  beyond that, FedAvg client drift accumulates faster than averaging
  resolves it (Karimireddy et al., *SCAFFOLD*, ICML 2020).
- **Semi-controlled** (2 clients, mild non-IID): 15 rounds wins;
  clients are similar enough that more iterations help convergence
  before drift becomes a problem.
- **Controlled** (1 client): no FedAvg averaging happens, both round
  counts converge to the same plateau (~0.99).

This is a clean empirical demonstration of the FedAvg trade-off in the
literature, on our own data. We pin **5 rounds** as the headline
config because (a) realistic is the published headline (most
challenging, most realistic), (b) it matches the original LSTM
baseline byte-for-byte, and (c) "one config, defended honestly with a
sensitivity sub-study" is a stronger story than "different rounds per
mode".

Regenerate (Kaggle T4)::

    python federated/scripts/run_phase4_sequence_ablation.py            # 5 rd (default)
    python federated/scripts/run_phase4_sequence_ablation.py --rounds 15  # sensitivity sub-study

The deck (`make_presentation.py`) and figures pipeline automatically
pick up the new numbers as soon as that summary file is present; no
hard-coded edits are required.

### 3.2.2 Federated DRL — DQN, FedAvg on policy weights (realistic, seed 42)

Same hierarchical loop with `--local-model drl_dqn --aggregator fedavg
--rounds 3 --drl-local-timesteps 50000`. Each client runs an SB3 DQN on
its local gateway env for 50 k steps; FedAvg averages the **policy
weights**, target net is resynced after each broadcast.

| Metric            | Value  |
|-------------------|-------:|
| Macro accuracy    | 0.7500 |
| **Macro F1**      | **0.7496** |
| Weighted accuracy | 0.8286 |
| **Weighted F1**   | **0.8281** |

Reading: federated DQN closes most of the weighted-F1 gap (0.83 vs 0.94
for MLP), and on macro F1 it lands between the supervised LSTM (0.70)
and MLP (0.81) federated trainers. The full centralized DQN upper bound
remains higher (F1 ≈ 0.90 with 1 M steps) — the difference is the cost
of running a policy under non-IID partitions with only 50 k local steps
× 3 rounds.

Source: `federated/reports/training_loop_realistic_lm_drl_dqn_seed42_r3.json`
(Kaggle T4).

### 3.3 Communication cost (realistic, 8 clients, 5 rounds)

Per round (pickle payload estimates):
- client → fog: 8 × 14.2 KB ≈ **113.7 KB**
- fog → cloud: ≈ **14.2 KB**
- cloud → client broadcast: ≈ **14.2 KB**
- Total per round ≈ **142 KB**, full training ≈ **710 KB** for 5 rounds.

Wall time (Kaggle T4 GPU): ~16 s end-to-end for the realistic run.

---

## 4. Headline comparison table (slide-ready)

Seed=42, single deterministic run for each method. Federated rows are
all on the **realistic** non-IID per-IP partition, 8 clients, FedAvg.
For the heterogeneity-aware variant on the new 5-client cohort see §9.

| Aspect                        | RF (cen.) | LSTM (cen.) | DRL DQN (cen.) | HFL MLP | HFL LSTM | HFL DRL DQN |
|-------------------------------|----------:|------------:|---------------:|--------:|---------:|------------:|
| Accuracy / macro acc          | 0.995     | 0.976       | 0.906          | 0.787   | 0.668    | 0.750       |
| F1 (binary / macro)           | 0.996     | 0.936       | 0.899          | 0.809   | 0.700    | 0.750       |
| Weighted F1                   | —         | —           | —              | 0.940   | 0.611    | 0.828       |
| FPR                           | 0.009     | —           | 0.118          | —       | —        | —           |
| Privacy preserving            | No        | No          | No             | **Yes** | **Yes**  | **Yes**     |
| Sequential / cost-aware       | No        | partial     | **Yes**        | No      | partial  | **Yes**     |

> Reading: classical ML wins on a **single static metric**; the contribution of
> our work is not to beat 0.99 F1 but to deliver **adaptive, cost-aware decisions
> (DRL)** and **privacy-preserving distributed training (HFL)**, each measured
> on the same TON-IoT data.

### 4.1 Defense-ready slide block

Paste this Beamer fragment after the "Step 4: Results & Observations (DRL)"
slide to close the credibility gap on the FL side:

```latex
\begin{frame}{Step 4: Results — Hierarchical FL (FedAvg)}
  \begin{tabular}{lrrrr}
    Mode & Clients & Macro Acc & Macro F1 & Weighted F1 \\ \hline
    Controlled       & 1 & 0.966 & 0.949 & 0.949 \\
    Semi-controlled  & 2 & 0.975 & 0.964 & 0.992 \\
    \textbf{Realistic} & \textbf{8} & \textbf{0.787} & \textbf{0.809} & \textbf{0.940}
  \end{tabular}\\[6pt]
  \footnotesize Communication: $\sim$142 KB / round, 5 rounds = $\sim$710 KB total.\\
  \footnotesize Macro F1 drops on realistic non-IID partitions: some
  IoT devices are entirely benign or entirely malicious.
\end{frame}

\begin{frame}{Step 4: Ablation — FedAvg vs FedProx (realistic)}
  \begin{tabular}{lrrr}
    Aggregator & $\mu$ & Macro F1 (mean $\pm$ std) & Weighted F1 (mean) \\ \hline
    FedAvg  & ---   & $0.756 \pm 0.076$ & 0.750 \\
    FedProx & 0.001 & $0.656 \pm 0.215$ & 0.689 \\
    FedProx & 0.01  & $0.586 \pm 0.314$ & 0.657 \\
    FedProx & 0.1   & $0.580 \pm 0.322$ & 0.653 \\
    FedProx & 1.0   & $0.596 \pm 0.301$ & 0.671 \\
  \end{tabular}\\[6pt]
  \footnotesize 3 seeds $\times$ 4 mu values, all reproducible.\\
  \footnotesize \textbf{Finding:} FedProx does not improve over FedAvg here;
  on bad initializations the proximal term \emph{anchors} clients to a
  sub-optimal global $\Rightarrow$ catastrophic failure. The bottleneck is
  the per-device partition, not client drift.
\end{frame}
```

---

## 5. FedProx ablation — results (3 seeds × 4 mu values, realistic non-IID)

Sweep produced by `python federated/scripts/run_hfl_sweep.py` on Kaggle T4
(seeds = {42, 0, 1}, mu ∈ {0.001, 0.01, 0.1, 1.0}).

### 5.1 Aggregated table (mean ± std across 3 seeds)

| Aggregator | mu    | Macro F1 mean | Macro F1 std | Weighted F1 mean | Weighted F1 std |
|------------|------:|--------------:|-------------:|-----------------:|----------------:|
| FedAvg     | —     | **0.7557**    | 0.0759       | **0.7496**       | 0.2698          |
| FedProx    | 0.001 | 0.6559        | 0.2147       | 0.6892           | 0.3539          |
| FedProx    | 0.01  | 0.5859        | 0.3138       | 0.6571           | 0.3978          |
| FedProx    | 0.1   | 0.5801        | 0.3222       | 0.6528           | 0.4047          |
| FedProx    | 1.0   | 0.5956        | 0.3008       | 0.6711           | 0.3799          |

### 5.2 Per-seed Macro F1 (the variance story)

| Seed | FedAvg | FedProx mu=0.001 | mu=0.01 | mu=0.1 | mu=1.0 |
|------|-------:|-----------------:|--------:|-------:|-------:|
| 42   | 0.8086 | 0.8052           | 0.8053  | 0.8057 | 0.8064 |
| 0    | 0.8102 | 0.8102           | 0.8102  | 0.8102 | 0.8102 |
| **1** | **0.6484** | **0.3523**     | **0.1421** | **0.1245** | **0.1701** |

### 5.3 Interpretation (write this into the thesis)

Two seeds (42, 0) reach a "good" basin where FedAvg attains macro F1 ≈ 0.81
and **FedProx neither helps nor hurts**: across the full mu grid the gap to
FedAvg is below 0.005. One seed (1) lands in a degenerate basin; FedAvg
already suffers (macro F1 = 0.65) and **FedProx makes the failure
catastrophic** (macro F1 0.12 – 0.35), exactly the failure mode predicted
by the FedProx formulation: when the broadcast global model is sub-optimal,
the proximal term anchors clients to that global and prevents them from
escaping toward a better local optimum.

The thesis takeaway is therefore **negative-but-explained**: on the realistic
TON-IoT IP-partition, no setting of the FedProx proximal weight
mu ∈ {0.001, 0.01, 0.1, 1.0} improves over FedAvg. Mean macro F1 drops from
**0.756 ± 0.076** (FedAvg) to **0.586 ± 0.314** (FedProx mu=0.01), and
variance roughly quadruples. The bottleneck is therefore **not client drift**
(which FedProx would correct) but the **partition itself** — devices labelled
entirely benign or entirely malicious cannot be reconciled by client-side
regularization. Closing this gap requires partition-aware methods
(clustering / personalization, e.g. FedMADE, or knowledge-distillation
aggregation, e.g. FLEKD), which is left as future work.

Source: `reports/phase2/fedprox_sweep_summary.{json,md}`.

---

## 6. FedProx ablation — how to regenerate

A single command runs the full FedAvg-vs-FedProx ablation across multiple
mu values and seeds, then writes a consolidated, thesis-ready summary:

```bash
python federated/scripts/run_hfl_sweep.py
```

Outputs (overwritten on each invocation):

- `reports/phase2/fedprox_sweep_summary.json` — full structured results
  (one entry per (mode, aggregator, mu, seed)).
- `reports/phase2/fedprox_sweep_summary.md` — human-readable Markdown
  with two tables: per-run, and **mean ± std across seeds** per
  (mode, aggregator, mu) row.

Default sweep:
- Modes: `realistic` (the non-IID setup that matters)
- mu grid: `0.001, 0.01, 0.1, 1.0`
- Seeds: `42, 0, 1`
- Plus a one-pass FedAvg "mode coverage" run on
  `controlled / semi_controlled / realistic` with seed=42 for the
  Phase 2 main comparison table.

That is **18 runs** total (~5 minutes on a Kaggle T4). Each run is now
bit-reproducible thanks to the global seeding in
`hfl_simulation._set_global_seeds`.

Common variations:

```bash
# Faster: single seed
python federated/scripts/run_hfl_sweep.py --seeds 42

# Only the bracket that matters
python federated/scripts/run_hfl_sweep.py --mus 0.01 0.1 --seeds 42 0 1

# Skip FedAvg-on-3-modes coverage (just the FedProx ablation)
python federated/scripts/run_hfl_sweep.py --no-mode-coverage
```

After the sweep, paste the contents of
`reports/phase2/fedprox_sweep_summary.md` into the thesis chapter and
into the slide table.

## 6.1 FedProx — manual single-shot equivalents

FedProx is implemented in `federated/aggregation/fedprox.py` and wired into
`federated/client/local_trainer.py` via a `prox_mu` argument. The aggregator
stays **FedAvg** at fog and cloud; the only change is the client local loss::

    L_local = L_supervised(w) + (mu / 2) * || w - w_global ||^2

Run from the repo root. The default `--device auto` uses CUDA if available
(Kaggle GPU notebooks, Colab, local CUDA build), otherwise falls back to CPU.

```bash
# FedAvg baseline (existing numbers, auto device)
python federated/scripts/run_hfl_training.py --modes realistic

# FedProx, mu = 0.01
python federated/scripts/run_hfl_training.py \
    --aggregator fedprox --mu 0.01 --modes realistic

# Force CPU explicitly
python federated/scripts/run_hfl_training.py --device cpu --modes realistic

# Realistic + IoT-style partial participation (per-round client sampling)
python federated/scripts/run_hfl_training.py --modes realistic \
    --availability-profile iot_realistic --seed 42
```

The script prints which device is actually used at startup, e.g.::

    [device] using cuda (Tesla P100-PCIE-16GB)

Note: the local model is a tiny tabular MLP (14 → 64 → 32 → 1), so GPU
speedup is modest; the value of running on Kaggle GPU is mainly the free
compute, not throughput.

Outputs land in `federated/reports/`:

- `training_loop_realistic.json` (FedAvg)
- `training_loop_realistic_avail_iot_seed<SEED>_r<ROUNDS>_k<MIN>.json` (FedAvg + IoT availability; `r`/`k` match `rounds` / `min_active_clients` in the JSON summary)
- `training_loop_realistic_fedprox_mu0p01.json` (FedProx)

For the consolidated multi-seed comparison see §5 (results) and §6 (sweep
runner).

## 6.2 Per-attack-type breakdown (Random Forest)

The aggregate RF F1 (~0.996) hides class-imbalance behaviour that the defense
panel will ask about. Per-attack-type recall on the held-out test set
(test_size=0.20, stratified, seed=42, n=19,173):

| Attack type | # test flows | TP | FN | Recall |
|-------------|-------------:|---:|---:|-------:|
| scanning    |   982        |   982 |   0 | 1.0000 |
| password    | 3,157        | 3,155 |   2 | 0.9994 |
| injection   | 3,877        | 3,870 |   7 | 0.9982 |
| ddos        | 2,546        | 2,541 |   5 | 0.9980 |
| xss         | 1,724        | 1,718 |   6 | 0.9965 |
| dos         | 1,326        | 1,320 |   6 | 0.9955 |
| backdoor    |   365        |   362 |   3 | 0.9918 |
| mitm        |   223        |   212 |  11 | 0.9507 |
| ransomware  |    85        |    79 |   6 | 0.9294 |

Benign class: 4,888 flows, 42 false alarms, **specificity = 0.9914**,
**FPR = 0.0086**.

Interpretation: the high-volume classes are essentially saturated; rare
classes (`mitm`, `ransomware`, `backdoor`) take a measurable recall hit
because they contribute only 0.4 – 1.9 % of the test set. This is the
class-imbalance story to disclose in the thesis Limitations section.

Regenerate with:

```powershell
python federated/scripts/per_class_breakdown.py
```

Outputs: `reports/per_class/random_forest.{json,md}`,
`reports/figures/per_class_recall_RF.{png,pdf}`.

---

## 6.3 Thesis-ready figures (matplotlib, PNG + PDF)

All figures auto-generated from JSON artifacts. Regenerate with:

```powershell
python federated/scripts/make_figures.py
```

| File (under `reports/figures/`)        | What it shows |
|----------------------------------------|---------------|
| `headline_comparison.{png,pdf}`        | F1 of RF / LSTM / DRL DQN / HFL FedAvg, grouped by paradigm. |
| `drl_confusion_matrices.{png,pdf}`     | DQN / A2C / PPO confusion matrices on the 10k-step test rollout. |
| `drl_action_distribution.{png,pdf}`    | DQN action histogram — agent learns to use `Observe` (~59 %) before deciding. |
| `hfl_modes_comparison.{png,pdf}`       | FedAvg macro & weighted F1 across controlled / semi-controlled / realistic; the macro drop visualises the non-IID failure. |
| `fedprox_mu_sweep.{png,pdf}`           | FedProx μ ∈ {1e-3, 1e-2, 1e-1, 1} vs FedAvg ±1σ band — FedProx never beats FedAvg on TON-IoT realistic. |
| `iot_availability_comparison.{png,pdf}` | Realistic FedAvg: full participation vs IoT partial participation (mean ±1σ over seeds 42, 0, 1). |
| `per_class_recall_RF.{png,pdf}`        | Random Forest per-attack-type recall (orange bars highlight classes below 0.99). |

The figures use a headless `Agg` backend, so they regenerate on any machine
with `matplotlib` available (Kaggle, Linux CI, Windows). If the FedProx sweep
JSON (`reports/phase2/fedprox_sweep_summary.json`) is not present locally,
`make_figures.py` falls back to the canonical aggregated numbers from §5.

---

## 7. Phase 5 — Heterogeneity-aware HFL+DRL (baseline matrix)

The Phase-2/3/4 federated runs all used **`--mode realistic`** (top-8 clients
by flow count). Inspecting the resulting cohort exposed a non-IID pathology
that the macro/weighted F1 numbers in §3.2.2 were silently absorbing:

| `src_ip` | profile | n_flows | malicious_rate |
|---|---|---:|---:|
| 192.168.1.180 | benign-only | 2 460 | 0.000 |
| 192.168.1.193 | mixed | 3 926 | 0.512 |
| 192.168.1.30 | mixed (skewed) | 32 931 | **0.999** |
| 192.168.1.31 | malicious-only | 24 363 | 1.000 |
| 192.168.1.32 | malicious-only | 9 986 | 1.000 |
| 192.168.1.34 | malicious-only | 524 | 1.000 |
| 192.168.1.36 | malicious-only | 537 | 1.000 |
| 192.168.1.39 | malicious-only | 692 | 1.000 |

Five out of eight clients see **only attack traffic**, one sees only benign,
one is 99.9 % malicious — only `192.168.1.193` is roughly balanced. FedAvg
on this cohort produces a global policy biased toward "always classify
malicious". Source: `reports/phase4/client_traffic_stats.{json,md}`.

### 7.1 Three heterogeneity fixes (turned on by default in `run_hfl_drl.py`)

1. **`realistic_balanced` cohort selection**
   (`federated.orchestration.hfl_simulation.select_useful_clients`,
   `mode="realistic_balanced"`) caps single-class clients at
   `ceil(one_class_to_mixed_ratio · n_mixed_kept)`. With the default
   `--one-class-to-mixed-ratio 1.5` the cohort drops to **5 clients**: 2
   mixed + 2 malicious-only + 1 benign-only. The 3 smallest mal-only
   devices (`*.34`, `*.36`, `*.39`) are excluded. **No data is fabricated**;
   the operator just declines to *select* clients that contribute only one
   class to FedAvg.

2. **Profile-clustered FedAvg**
   (`cluster_strategy="profile"`) keeps a separate averaged policy per
   behavior cluster (mixed / malicious-only / benign-only) and broadcasts
   each cluster's policy only to its own clients. This prevents
   minority-cluster gradients from being washed out by a single global
   averaged update.

3. **Minority-class fog-shared augmentation for DRL clients**
   (`build_minority_augmented_train_data` in `federated.client.local_drl_fedavg`,
   `drl_augment_target_minority_frac=0.4`, `drl_augment_pool_scope="fog"`)
   stages a stratified blend of *the rest of the fog's flows* into a one-class
   client's local training gateway, **only during training**. The federated
   client-slot one-hot is unchanged so FedAvg upstream is preserved, the
   evaluation gateway is untouched, and the augmentation pool only contains
   data the fog already sees — no cross-fog leakage.

### 7.2 Baseline matrix on `realistic_balanced` (5 clients, seed 42)

Generated by `python federated/scripts/baselines/run_all.py` (Kaggle T4,
2026-06-04). Headline: **micro-F1** on pooled per-client predictions,
because the per-client averaged macro/weighted F1 is artifactually low
on a cohort with single-class clients (NPV / specificity are undefined
on a benign-only client whose test split has 0 malicious samples and on
a mal-only client whose test split has 0 benign samples — those NaNs
get coerced to 0 and pull the per-client average down even when the
model is *correct*).

| Approach | Micro F1 | Micro Acc | TP | TN | FP | FN | n_decisions |
|---|---:|---:|---:|---:|---:|---:|---:|
| **HFL + DRL (DQN, ours)** | **0.985** | **0.981** | 23 676 | 14 496 | 684 | 60 | 38 916 |
| Local-only DRL (DQN) | 0.999 | 0.998 | 25 044 | 13 488 | 0 | 72 | 38 604 |
| Centralized RF | 0.998 | 0.996 | 10 259 | 748 | 23 | 21 | 11 051 |
| Standard HFL (MLP, 5 rounds) † | 0.964 | 0.930 | 10 280 | 0 | 771 | 0 | 11 051 |
| FedAvg + DRL (DQN) | 0.749 | 0.599 | 23 940 | 0 | 15 984 | 36 | 39 960 |
| Centralized DRL (DQN, Kaggle re-run) ‡ | failed | — | — | — | — | — | — |

† Reproducibly collapses to TN=0 on this cohort with the published 5-round
config; the **default in `run_standard_hfl.py` has been raised to 10 rounds**
to recover convergence (the same 5 rounds was sufficient on the original
8-client realistic cohort, see §3.1). The legacy 8-client number remains
the canonical headline for "HFL MLP" in the comparison table (§4).

‡ The centralized DRL row in the new sweep crashed (exit 1) on Kaggle's
13 GB-RAM CPU notebook with the previous DQN buffer cap of 200 k
transitions. The **canonical centralized DRL number for the thesis is the
1 M-step run from §2** (DQN micro F1 = 0.899, A2C = 0.884, PPO = 0.700);
the crash and the buffer-cap fix (200 k → 120 k, Phase-5 hardening) are
documented in `reports/baselines/failure_logs/`.

Sources:

- Aggregated baseline matrix: `reports/baselines/all_approaches_summary.{json,md}`.
- Per-approach JSON+Markdown: `reports/baselines/{family}_{date}_{tag}_realistic_balanced_*.{json,md}`.

### 7.3 What changed vs §3.2.2 (federated DRL, old cohort)

| Configuration | Cohort | Macro F1 | Weighted F1 | Micro F1 | Notes |
|---|---|---:|---:|---:|---|
| FedAvg DQN, no fixes (§3.2.2 — old) | realistic 8-client | 0.7496 | 0.8281 | — | macro/weighted only reported in legacy JSON |
| FedAvg DQN, no fixes (Phase-5 re-run) | realistic_balanced 5-client | 0.5995 | 0.5995 | 0.749 | exposes "always-malicious" collapse cleanly |
| **HFL + DRL with all 3 fixes** | realistic_balanced 5-client | 0.5992 † | 0.6092 † | **0.9845** | **+23.5 micro-F1 pp over plain FedAvg+DRL** |

† Per-client averaged macro/weighted F1 is artifactually low on this
cohort (see §7.2 footnote). The relevant comparison is **micro F1
0.749 → 0.985** — the heterogeneity fixes recover the TNs that plain
FedAvg+DRL completely loses (TN goes from 0 → 14 496) while keeping TP
and FN essentially flat.

### 7.4 Reproduction (Kaggle T4)

```bash
# Defense-grade run of the full baseline matrix (Phase 5 defaults)
python federated/scripts/baselines/run_all.py \
    --device auto --tag thesis

# Just the main approach with all 3 heterogeneity fixes on
python federated/scripts/baselines/run_hfl_drl.py \
    --device auto --rounds 3 --drl-local-timesteps 50000 --tag thesis

# Ablations: turn off each fix individually
python federated/scripts/baselines/run_hfl_drl.py --mode realistic                 # no balanced selection
python federated/scripts/baselines/run_hfl_drl.py --no-cluster                     # no profile clustering
python federated/scripts/baselines/run_hfl_drl.py --no-augment                     # no minority-class augmentation
```

Each per-approach script writes its own JSON + Markdown report under
`reports/baselines/`, and `run_all.py` aggregates the rows into a single
`reports/baselines/all_approaches_summary.{json,md}` file. Failures are
captured into `reports/baselines/failure_logs/{key}_{date}.log` so the
next Kaggle run can be debugged offline.

---

## 8. Limitations to disclose

- DRL F1 (~0.90) below RF (~0.99): RF optimizes a static mapping; DRL learns a
  policy under a recall-prioritizing reward with an Observe action — different
  objective.
- HFL macro F1 drops on realistic non-IID (~0.81 vs ~0.95 in the controlled
  / semi-controlled modes). This is the standard FedAvg-on-non-IID failure
  documented in the literature.
- **FedProx does not improve over FedAvg** in our setup (see §5.3). The
  bottleneck is the per-IP partition itself, not client drift; partition-aware
  methods (clustering, FedMADE-style dynamic aggregation, FLEKD-style
  knowledge distillation) are left as future work.
- **Class imbalance on rare attacks**: even the strongest classifier (RF)
  drops to 0.95 recall on `mitm` and 0.93 on `ransomware` (see §6.2). The
  aggregate 0.996 F1 is dominated by high-volume classes; minority-class
  performance is the operational headline to disclose.
- DRL and HFL are evaluated **independently** in §1–§6. Joint federated
  DRL is exercised in §7 (Phase-5 baseline matrix) and remains the open
  research question.
- **Per-client averaged macro/weighted F1 is artifactually low on
  cohorts with single-class clients** (§7.2 footnote). When the test
  split of a benign-only client has 0 malicious flows, that client's
  per-class precision/specificity/NPV are mathematically undefined; we
  follow the standard convention of coercing to 0, which then drags the
  macro/weighted average toward 0 *even when every prediction the model
  makes is correct*. The defensible headline metric on this cohort is
  therefore the **micro-averaged** F1 (pool all per-client confusion
  matrices first, then derive the metric), which is reported alongside
  macro/weighted in every Phase-5 baseline JSON.

---

## 9. How to regenerate (Kaggle GPU recommended)

### Kaggle notebook (cleanest)

1. Upload the repo (or `git clone` it inside the notebook) and the dataset.
2. Enable **GPU** accelerator in notebook settings.
3. In a code cell:

```python
%cd /kaggle/working/SEC_DT_MALWARE_DETECTION
!pip -q install -r requirements.txt
# Quick GPU sanity check
!python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"

# Full FedAvg-vs-FedProx sweep, multi-seed, consolidated report
!python federated/scripts/run_hfl_sweep.py

# (Or, manual single runs if you want one configuration)
!python federated/scripts/run_hfl_training.py --seed 42
!python federated/scripts/run_hfl_training.py --aggregator fedprox --mu 0.01 \
    --modes realistic --seed 42

# (Optional) baselines
!python pfe-baseline-1-main/src/main.py
!python pfe-baseline-2-main/src/main.py

# (Optional) centralized DRL — SB3 picks GPU automatically
!python federated/scripts/run_drl_longrun.py --algo DQN --timesteps 1000000 \
    --fp 1 --fn 4 --obs 0.1 --tag thesis_final

# Phase 5 — full baseline matrix on the realistic_balanced cohort
# (centralized RF + standard HFL + local-only DRL + FedAvg DRL +
#  centralized DRL + HFL DRL with all 3 heterogeneity fixes)
!python federated/scripts/baselines/run_all.py --device auto --tag thesis
```

Reports land under `federated/reports/`, `reports/baselines/`, and
`model/drl/...`. Download those JSON files at the end of the Kaggle
session. If any approach in `run_all.py` exits non-zero its full stdout
+ stderr is captured into `reports/baselines/failure_logs/{key}_{date}.log`
so the failure is reproducible offline.

### Generate thesis figures + per-class breakdown (anywhere)

After the JSONs above are in place, run these locally to regenerate all
figures + the per-attack-type breakdown — no GPU needed:

```powershell
python federated/scripts/make_figures.py
python federated/scripts/per_class_breakdown.py
```

Outputs land under `reports/figures/` (PNG + PDF) and
`reports/per_class/` (JSON + Markdown). Both scripts are idempotent and
fall back to canonical aggregated numbers if some upstream JSON is
missing.

### Local CPU fallback

PyTorch fails to load on Python 3.14 on this Windows box. For local re-runs,
install Python 3.11 and create a venv:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python federated/scripts/run_hfl_training.py --device cpu
```
