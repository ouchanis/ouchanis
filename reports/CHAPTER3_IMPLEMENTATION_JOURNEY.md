# Chapter 3 — Implementation Journey, Results, and Lessons Learned

**Purpose:** Single reference for writing and defending the *Implementation and Results* chapter.  
**Sources:** `reports/THESIS_RESULTS.md`, `reports/phase1/THESIS_NOTES.md`, phase reports, `reports/chapter3_implementation_and_results.tex`, Kaggle training logs, and prior Cursor sessions (IoT availability, GPU/progress bars, federated DRL improvements, baseline matrix, chapter edits).

**Thesis focus:** Reinforcement learning for IoT malware detection inside a hierarchical federated learning (HFL) platform, evaluated on TON-IoT and demonstrated in a UE5 smart-home digital twin.

---

## 0. How to use this document in Chapter 3

This file is not only a log of results. It is the **implementation story** that
should make Chapter 3 feel strong, scientific, and honest. The chapter should
not read like a list of scripts; it should read like a sequence of engineering
decisions driven by evidence.

**Recommended chapter arc**

1. **Start with the system goal:** build a privacy-preserving, sequential IDS
   for heterogeneous IoT devices, then visualize it in a digital twin.
2. **Explain the implementation layers:** dataset pipeline, centralized
   trainers, HFL orchestration, DRL gateway, evaluation/figures, and UE5/MQTT
   deployment.
3. **Show the baseline ceiling first:** RF and centralized DQN establish what
   is possible without federation.
4. **Introduce the real problem:** per-device partitions are non-IID; some
   devices are benign-only or malicious-only, so naive local/federated learning
   collapses in predictable ways.
5. **Use each experiment as a diagnosis:** reward shaping, FedProx, IoT
   availability, sequence calibration, profile clustering, and minority-class
   augmentation were not random trials; each one answered a specific failure.
6. **Report negative results clearly:** FedProx, sampler balancing, extra FL
   rounds, and larger DQN budgets all taught something useful.
7. **End with the main contribution:** heterogeneity-aware HFL+DRL recovers
   benign specificity and reaches **0.985 micro-F1** on the
   `realistic_balanced` cohort, while preserving the FL privacy constraint.

**One-sentence thesis framing**

> The strongest contribution is not beating a centralized Random Forest; it is
> showing how a sequential DRL detector can be made compatible with hierarchical
> federated learning under realistic IoT heterogeneity, and documenting the
> conditions under which naive FL fails.

**Important warning for writing**

- Do **not** claim that the UE5 twin runs live federated DRL. The live demo path
  loads a centralized DQN checkpoint; the federated DRL contribution is evaluated
  offline through reproducible HFL experiments.
- Do **not** hide the Random Forest result. Use it as the static supervised
  ceiling, then explain why DRL/HFL solve a different operational problem.
- Do **not** use one metric everywhere without context. Use binary F1 for
  centralized baselines, macro/weighted F1 for the original 8-client HFL
  studies, and pooled **micro-F1** for the Phase-5 `realistic_balanced`
  federated DRL matrix because single-class clients distort per-client macro
  averages.

---

## 1. Executive summary

We built a **five-layer platform** (data → training → federated orchestration → serving → digital twin) that compares:

| Paradigm | Role in thesis |
|----------|----------------|
| Centralized RF / LSTM | Supervised ceiling |
| Centralized DRL (DQN/A2C/PPO) | Headline sequential, cost-aware detector |
| HFL supervised (MLP / LSTM / GRU) | Privacy-preserving baseline |
| HFL + DRL | **Main contribution** — federated policy learning under non-IID IoT partitions |

The work progressed in **five experimental phases**. Early phases proved DRL works centrally and that per-device non-IID data breaks naive federated training. Later phases added IoT availability, sequence-model improvements, FedProx ablations, and a **heterogeneity-aware federated DRL stack** that raised micro-F1 from **0.749 → 0.985** on the hard realistic-balanced cohort.

The chapter is strongest when it tells an **honest scientific story**: not “we beat 0.99 F1,” but “we deliver privacy-preserving, sequential, heterogeneity-aware detection with measured trade-offs.”

---

## 1.1 Recovered implementation audit trail

This section summarizes what was recovered from the local project notes and
saved conversation summaries. It is useful when writing the "implementation
journey" part because it explains **why the project changed direction** at each
stage.

| Source | What it preserves | How it strengthens Chapter 3 |
|--------|-------------------|-------------------------------|
| `instructions/docs/CONVERSATION_SUMMARY_PHASES.md` | Early alignment between the PDF/literature plan and the implementation phases | Shows that centralized DRL and supervised FL were originally separate tracks, and that federated DRL became an advanced extension after the foundations were stable |
| `reports/phase1/THESIS_NOTES.md` | Centralized DRL setup, reward shaping, per-fog collapse, and reproducibility scripts | Gives the first clear failure mode: local DRL works only when class diversity exists |
| `reports/THESIS_RESULTS.md` | Consolidated thesis numbers, FedProx sweep, IoT availability, sequence ablations, Phase-5 baseline matrix | Acts as the numerical source of truth for Chapter 3 tables |
| `reports/phase4/final_improvement_results.md` | Sequence-model improvements and flat federated DQN budget tests | Shows the transition from "train longer" to "fix the heterogeneity structure" |
| `reports/phase4/federated_drl_improvements.md` | Diagnosis of the 0.75 federated DRL ceiling, profile clustering, SB3 tuning, personalization wiring | Explains why the federated DRL failure was partly metric-related and partly policy collapse |
| `reports/phase4/client_traffic_stats.*` | Per-client malicious rates and traffic volumes | Provides hard evidence that the realistic cohort is severely non-IID |
| `reports/phase4/sequence_calibration_findings.md` | Gradient clipping no-op, 15-round regression, GRU drift tolerance | Converts failed mitigations into defensible ablation findings |
| `reports/baselines/` | Per-approach baseline outputs on the final cohort | Supports the final apples-to-apples comparison between local-only, standard HFL, FedAvg DRL, and HFL+DRL |

**What changed from the early plan**

The early plan separated the work into:

- Phase 1: centralized DRL IDS.
- Phase 2: supervised federated IDS.
- Optional extension: federated RL / DRL-assisted FL.

The final project kept that structure but pushed the optional extension much
further. Federated DRL became a full Phase-5 contribution after the supervised
HFL and sequence-model studies exposed the central problem: the original
per-`src_ip` cohort was not merely mildly non-IID; it contained many one-class
clients. This made naive global averaging structurally fragile.

**Strong chapter interpretation**

The implementation journey is therefore a progression from **algorithm
construction** to **system diagnosis**:

- first, prove the DRL gateway can learn a sequential detector;
- then, prove HFL can train without sharing raw data;
- then, expose how realistic IoT partitions break naive training;
- finally, add heterogeneity-aware mechanisms that match the observed failure.

---

## 2. Implementation timeline (phases)

### Phase 0 — Foundations (before Phase 1)

**What was built**

- TON-IoT cleaning pipeline: 14 numeric features, binary label, attack-family metadata for diagnostics.
- Per-`src_ip` partitioning → natural federated clients (one IoT device ≈ one IP).
- Temporal split inside each client: **70% train / 15% val / 15% test** (row order preserved).
- **Data bundle** artefact: fitted `StandardScaler`, encoders, device indices — reused at train and inference to avoid train/serve drift.
- Centralized baselines: Random Forest (F1 ≈ 0.996), LSTM (F1 ≈ 0.936).

**Important design choices**

- Client unit = `src_ip` (realistic non-IID, not random shards).
- Macro vs weighted F1: macro = unweighted mean over clients; weighted = sample-count weighted. Both matter for interpreting federated results.

---

### Phase 1 — Centralized DRL gateway

**Goal:** Prove sequential IDS with ternary actions works on TON-IoT before federating.

**Implementation**

- Gymnasium env (`federated/drl_gateway/env.py`): sliding window W=10, device one-hot, fill-ratio scalar.
- Actions: **Benign / Malicious / Observe**; minimum 3 Observe steps before terminal decision.
- Reward (centralized): +1 correct, −2 wrong, −0.1 Observe (symmetric FP/FN in headline run).
- SB3 trainers: DQN, A2C, PPO; offline eval via `federated/drl_gateway/evaluate.py`.
- Repro scripts: `run_drl_sweep.py`, `run_drl_longrun.py`, `run_phase1.sh`.

**Headline results** (`reports/phase1/centralized_drl/drl_test_metrics.json`)

| Algo | Steps | Accuracy | F1 | FPR | Notes |
|------|------:|---------:|---:|----:|-------|
| **DQN** | 1M | 0.906 | **0.899** | 0.118 | Best DRL; ~59% Observe actions |
| A2C | 750k | 0.887 | 0.884 | 0.135 | Close second |
| PPO | 750k | 0.700 | 0.699 | 0.089 | Undertrained at this budget |

**Experiments in Phase 1**

1. **Reward shaping ablation** (5 configs × 3 algos × 2 fogs): FN-heavy rewards drive recall ≈ 1.0 on balanced fogs.
2. **Per-fog non-IID stress test**: fog 1 collapses to “always Malicious” (TN≈0, FPR=1.0) at both 25k and **500k** steps → **partition problem, not training budget**.

**Key finding that motivates Phase 2**

> Per-fog DRL under realistic non-IID partitions collapses when local data lacks one class. Federated aggregation is needed to share signal across heterogeneous devices.

**Artifacts:** `reports/phase1/THESIS_NOTES.md`, `realistic_fog_sweep/`, `realistic_long_run/`.

---

### Phase 2 — Hierarchical federated learning (supervised MLP)

**Goal:** Federate supervised detectors; measure non-IID impact; compare FedAvg vs FedProx.

**Implementation**

- In-house HFL stack: cloud → fog → IoT clients, FedAvg on weights.
- Cohort regimes:
  - **Controlled** (1 client)
  - **Semi-controlled** (2 clients)
  - **Realistic** (top-8 clients by flow count)
- Supervised update weighting: √n_k (reduce domination by huge clients).
- Global seeding for bit-reproducibility.

**Headline results** (MLP, FedAvg, seed 42, 5 rounds)

| Mode | Clients | Macro F1 | Weighted F1 |
|------|--------:|---------:|--------------:|
| Controlled | 1 | 0.949 | 0.949 |
| Semi-controlled | 2 | 0.964 | 0.992 |
| **Realistic** | **8** | **0.809** | **0.940** |

**Communication cost:** ~142 KB/round, ~710 KB total (5 rounds, 8 clients).

**FedProx ablation (negative result)**

- 3 seeds × μ ∈ {0.001, 0.01, 0.1, 1.0}.
- FedAvg: macro F1 **0.756 ± 0.076**.
- Best FedProx: **0.586 ± 0.314** (worse, higher variance).
- Seed 1 lands in bad basin; FedProx **anchors** clients to sub-optimal global → catastrophic failure.

**Thesis takeaway:** Bottleneck is **partition skew** (single-class clients), not client drift. FedProx does not help here.

**Artifacts:** `federated/reports/training_loop_*.json`, `reports/phase2/fedprox_sweep_summary.*`.

---

### Phase 3 — IoT device availability (system heterogeneity)

**Goal:** Answer defense question: “All 8 devices participate every round — is that realistic?”

**Problem discovered in conversation**

Real IoT devices sleep, lose connectivity, and drop out. Full participation overstates FL performance.

**Implementation**

- Four availability profiles (round-robin on sorted client IDs):
  - always-on (~0.95)
  - battery-periodic (~0.50–0.70)
  - LPWAN sleep-cycled (~0.20–0.30)
  - mobile intermittent (~0.10–0.20)
- Per-round Bernoulli participation; sample-weighted FedAvg over **active clients only**.
- Optional floor K = min active clients per round.
- Default **20 rounds** for IoT availability runs (vs 5 for full participation).
- UE5 twin mirrors same four classes for demo (`sec:dep-twin-availability` in chapter).

**Results** (realistic, FedAvg MLP, 3 seeds)

| Condition | Macro F1 | Weighted F1 |
|-----------|---------:|------------:|
| Full participation (seed 42) | 0.810 | 0.940 |
| IoT availability profile | **0.688 ± 0.172** | **0.699 ± 0.341** |

**Struggle:** Early 1-round smoke runs looked catastrophic (macro F1 ≈ 0.02) because too few rounds + harsh participation. **Fix:** longer training (20–30 rounds), multi-seed reporting, dedicated study script `run_iot_availability_study.py`.

**Important point for chapter:** High variance across seeds is itself a **defensible finding** — system heterogeneity injects instability; motivates async FL / FedNova as future work.

**Artifacts:** `reports/phase3/iot_availability_study.*`, figure `iot_availability_comparison.{png,pdf}`.

---

### Phase 4 — Sequence models + federated DRL tuning

#### 4a — Federated LSTM / GRU

**First federated LSTM result** (realistic, seed 42): macro F1 **0.700**, weighted F1 **0.611** (below centralized LSTM).

**Problems tried → outcomes**

| Attempt | Problem | Outcome |
|---------|---------|---------|
| WeightedRandomSampler + pos_weight | Double class correction | **Removed** — realistic macro F1 collapsed to 0.35 (LSTM) |
| Gradient clipping | Stabilize RNN | **No-op** at hidden=64, lr=1e-4 — kept as optional knob |
| 15 rounds instead of 5 | More convergence | **Regression** for LSTM (−0.126 macro F1) — FedAvg drift |
| Personalized head + capped pos_weight + profile clustering | One-class clients cancel in FedAvg | **Big win** — GRU macro F1 **0.605 → 0.869** |

**Best supervised federated result**

- Improved GRU, seq len 10, profile clustering: macro F1 **0.869**, weighted F1 **0.965**.

**Pinned config:** `--rounds 5 --seq-grad-clip 0.0` (single honest config across LSTM/GRU).

**Sensitivity sub-finding:** Optimal rounds **inversely correlate with heterogeneity** (5 rd realistic, 15 rd semi-controlled).

#### 4b — Federated DRL (first pass)

**Setup:** DQN, FedAvg on policy weights, 3 rounds × 50k local steps, realistic 8-client cohort.

| Metric | Value |
|--------|------:|
| Macro F1 | 0.750 |
| Weighted F1 | 0.828 |

**Problem:** Results stuck at ~0.75 regardless of budget (5k–100k steps). Diagnosis:

1. **Metric artifact:** 1 benign-only client of 8 forces macro F1 contribution = 0 (undefined per-class metrics → zero_division=0).
2. **Policy collapse:** FedAvg on Q-network weights → global policy drifts to **always malicious** (TN=0 on balanced cohort).

**Improvements attempted (Phase 4b)**

| Lever | Result |
|-------|--------|
| Profile-cluster FedAvg for DRL | Same idea as supervised GRU — headline lever |
| Round-aware SB3 hyperparameters (soft DQN targets, PPO entropy) | PPO improved; A2C regressed when n_steps bumped — reverted |
| Personalization fine-tune (3k steps) | Minimal DQN gain at first; aggressive adapter preset added later |

**Artifacts:** `reports/phase4/federated_drl_improvements.md`, `final_improvement_results.md`, `sequence_calibration_findings.md`.

---

### Phase 5 — Heterogeneity-aware federated DRL + baseline matrix

**Trigger:** Inspecting per-client traffic (`reports/phase4/client_traffic_stats.*`) exposed pathological cohort:

- 5/8 clients: malicious-only
- 1/8: benign-only
- 1/8: ~balanced mixed
- 1/8: 99.9% malicious (“mixed” in name only)

Plain FedAvg+DRL on this partition is structurally doomed.

**Three fixes (enabled by default in `run_hfl_drl.py`)**

1. **`realistic_balanced` cohort selection** — keep all mixed clients; cap single-class clients at ⌈1.5 × n_mixed⌉ → **5 clients** (2 mixed, 2 mal-only, 1 benign-only). No synthetic data.
2. **Profile-clustered FedAvg on policy weights** — separate policies for mixed / malicious_only / benign_only clusters.
3. **Minority-class fog-shared augmentation** — blend opposite-class flows into one-class clients’ **training** gateway only (fog scope, 40% target minority fraction). Eval gateway untouched.

**Baseline matrix** (realistic_balanced, DQN, seed 42) — **micro-F1** as headline (pools confusion counts first)

| Approach | Micro F1 | TN | FPR | Notes |
|----------|---------:|---:|----:|-------|
| Local-only DRL | 0.999 | 13,488 | 0.000 | Upper bound; no shared global policy |
| **HFL + DRL (3 fixes)** | **0.985** | **14,496** | **0.045** | **Main thesis result** |
| FedAvg + DRL (no fixes) | 0.749 | 0 | 1.000 | Always-malicious collapse |

**Gain:** +23.5 percentage points micro-F1 vs plain FedAvg+DRL; recovers benign specificity without losing attack recall.

**Per-approach scripts:** `federated/scripts/baselines/run_*.py`, aggregator `run_all.py`.

**Engineering hardening**

- Centralized DRL Kaggle crash: replay buffer 200k → 120k (RAM limit on 13 GB CPU notebook).
- GPU + tqdm progress bars added across training scripts (`--device auto` → CUDA on Kaggle T4).
- `make_best_results_table.py` → consolidated figure for chapter.

**Artifacts:** `reports/baselines/`, `reports/figures/best_results_table.{png,pdf}`.

---

### Phase 6 — Deployment (UE5 digital twin)

**Not a training phase, but completes the implementation story.**

- 10 IoT devices as UE5 `AIoTDevice` actors; status lights (blue/green/yellow/red).
- MQTT over TLS (port 8883): telemetry, alerts, attack injection topics.
- Python inference service loads **centralized DQN checkpoint** + data bundle; federated DRL evaluated offline.
- Attack injector drives malicious traffic modes; operator sees in-world PIE demo.

**Chapter sections:** `sec:dep-twin`, `sec:dep-mqtt` in `chapter3_implementation_and_results.tex`.

---

## 2.1 Implementation decision ledger

Use this table when writing the "Implementation" subsection. It links the
project's major design choices to the practical reason behind them and to the
artifact that proves the choice was implemented.

| Decision | Why it was made | Evidence / implementation |
|----------|-----------------|---------------------------|
| Partition clients by `src_ip` | Models an IoT device/fog setting better than IID random shards | `federated/client/partition.py`, `reports/phase4/client_traffic_stats.md` |
| Preserve temporal order inside clients | Prevents future flows leaking into train data and supports sequential windows | `federated/client/sequences.py`, per-client 70/15/15 split in reports |
| Use one fitted data bundle | Keeps train, offline evaluation, and MQTT inference consistent | Dataset preprocessing + gateway prep in `federated/drl_gateway/` |
| Add `Observe` as a third DRL action | Models operational delay: the detector can wait for more evidence before deciding | `federated/drl_gateway/env.py`, DQN action histogram figure |
| Report FPR and confusion counts | Malware detection must care about false alarms, not only F1 | `federated/drl_gateway/evaluate.py`, `reports/figures/drl_confusion_matrices.*` |
| Build HFL in-house | Needed control over cloud/fog/client topology, availability, clustering, and DRL policies | `federated/orchestration/hfl_simulation.py`, `federated/fog/fog_node.py`, `federated/cloud/cloud_server.py` |
| Weight supervised aggregation by sample count / adjusted count | Avoids tiny clients dominating while still respecting local data volume | HFL reports in `federated/reports/` |
| Add IoT availability profiles | Full participation is unrealistic for battery/mobile/LPWAN devices | `federated/orchestration/iot_profiles.py`, `reports/phase3/` |
| Keep FedProx as an ablation, not a final fix | It did not solve single-class partition skew and increased variance | `reports/THESIS_RESULTS.md` §5 |
| Add GRU beside LSTM | Tests whether a smaller recurrent architecture is more stable under FedAvg | `federated/models/gru.py`, `reports/phase4/sequence_ablation_summary.json` |
| Add profile-clustered aggregation | Prevents benign-only and malicious-only clients from cancelling each other in one global average | `federated/orchestration/hfl_simulation.py`, Phase-4/5 reports |
| Use fog-local minority augmentation for DRL training | Gives one-class DRL clients a minimal opposite-class signal without altering evaluation data | `federated/client/local_drl_fedavg.py`, Phase-5 baseline matrix |
| Use pooled micro-F1 for final DRL matrix | Per-client macro F1 is distorted when clients have only one class | `reports/THESIS_RESULTS.md` §7.2 |
| Separate live demo from offline HFL+DRL evaluation | Avoids overclaiming deployment maturity while still showing end-to-end feasibility | UE5/MQTT notes in Chapter 3; federated results remain offline |

**Best way to describe the architecture**

The implementation is modular: data preparation produces shared artifacts;
centralized trainers establish reference performance; the HFL orchestrator
reuses the same client partitions for MLP/LSTM/GRU/DRL; evaluation scripts
convert JSON reports into tables and figures; the digital twin consumes the
trained centralized DQN through an inference service. This separation is what
made the later ablations possible without rewriting the whole project.

---

## 3. Cross-paradigm results (best published numbers)

| Approach | Cohort | Main metric | Value | Privacy | Sequential |
|----------|--------|-------------|------:|:-------:|:----------:|
| Centralized RF | full TON-IoT | F1 | 0.996 | No | No |
| Centralized LSTM | full TON-IoT | F1 | 0.936 | No | partial |
| Centralized DQN | full TON-IoT | F1 | 0.899 | No | **Yes** |
| HFL MLP | realistic 8-client | Macro F1 | 0.809 | **Yes** | No |
| HFL improved GRU | realistic 8-client | Macro F1 | 0.869 | **Yes** | partial |
| HFL + DRL (3 fixes) | realistic_balanced 5-client | **Micro F1** | **0.985** | **Yes** | **Yes** |

Full table + figure: `python federated/scripts/make_best_results_table.py` → `reports/figures/best_results_table.pdf`.

---

## 4. Problems → solutions (quick reference)

| # | Problem | Root cause | Solution | Where documented |
|---|---------|------------|----------|------------------|
| 1 | Per-fog DRL FPR=1.0 | Fog training set lacks benign windows | Motivate HFL; later: profile clustering + augmentation | Phase 1 THESIS_NOTES |
| 2 | HFL macro F1 drops (0.81 vs 0.95) | Single-class clients under per-IP partition | Report macro + weighted; profile clustering for sequences | §3.1 THESIS_RESULTS |
| 3 | FedProx worse than FedAvg | Partition skew, not drift | Negative ablation; keep FedAvg | §5 THESIS_RESULTS |
| 4 | IoT availability variance | Partial participation + non-IID | 20 rounds, multi-seed mean±σ, floor K | Phase 3 |
| 5 | Federated LSTM weighted < macro | Large skewed clients dominate | Capped pos_weight, personalized head, clustering | Phase 4 final results |
| 6 | Class-balanced sampler hurt FL | Sampler × pos_weight double correction | Removed; documented negative result | sequence_balanced_sampler_negative_result.md |
| 7 | 15 FL rounds hurt LSTM | FedAvg client drift (SCAFFOLD pathology) | Revert to 5 rounds; sensitivity sub-study | sequence_calibration_findings.md |
| 8 | Federated DRL stuck at 0.75 macro | Metric artifact + always-malicious collapse | realistic_balanced + cluster + augment; **micro-F1** headline | Phase 5 / §7 THESIS_RESULTS |
| 9 | Macro F1 ~0.60 despite good policy | Undefined metrics on single-class test splits | Use micro-F1, specificity, pooled TN/FP | tab:des-fed-drl-matrix |
| 10 | Training always on CPU | Missing `--device` in DRL scripts | `resolve_device('auto')`, SB3 device plumbing | Chat 117a3f97 |
| 11 | Kaggle centralized DRL OOM | 200k replay buffer | Cap 120k; log failures to failure_logs/ | Phase 5 notes |
| 12 | Standard HFL MLP TN=0 on balanced cohort | 5 rounds insufficient for new cohort | Default 10 rounds in `run_standard_hfl.py` | THESIS_RESULTS §7.2 |

---

## 5. Experiments that strengthened Chapter 3

Use these as “we did not just report one number — we diagnosed and ablated” evidence.

### 5.1 Cohort / partition studies

- Controlled → semi → realistic → **realistic_balanced** progression.
- Client traffic profile table (Table `tab:des-client-profiles`).
- Client traffic stats script: `run_client_traffic_stats.py`.

### 5.2 Aggregator ablations

- FedAvg vs FedProx (μ grid, 3 seeds) — **negative result**, well explained.
- Profile clustering on/off for GRU and DRL.

### 5.3 Training budget / hyperparameter sweeps

- DRL reward grid (Phase 1): fp/fn/observe costs.
- Federated DQN timesteps: 5k / 50k / 100k — flat macro F1 → not undertraining.
- Sequence length sweep: 5 / 10 / 20 / 30.
- FL rounds sensitivity: 5 vs 15 by cohort mode.

### 5.4 System realism

- IoT availability profiles + participation matrix figure.
- Communication cost measurement (~142 KB/round).

### 5.5 Baseline matrix (apples-to-apples)

Six approaches on same realistic_balanced partition:

1. Centralized RF  
2. Standard HFL (MLP)  
3. Local-only DRL  
4. FedAvg + DRL (no fixes)  
5. Centralized DRL (canonical Phase 1 numbers)  
6. **HFL + DRL (3 fixes)** ← thesis headline  

Regenerate: `python federated/scripts/baselines/run_all.py --device auto --tag thesis`

### 5.6 Figures pipeline

`python federated/scripts/make_figures.py` produces:

- headline_comparison, hfl_modes_comparison, fedprox_mu_sweep  
- iot_availability_comparison, drl_action_distribution, drl_confusion_matrices  
- per_class_recall_RF, best_results_table  

---

## 6. Struggles and engineering lessons

1. **Kaggle session loss** — Phase 1 artifacts pinned under `reports/phase1/` so thesis numbers survive notebook restarts.

2. **Metric choice matters more than extra training** — Weeks chasing “better F1” on federated DRL before realizing macro F1 was **mathematically capped** by benign-only clients and mispooled TN=0 collapse.

3. **Negative results are valuable** — FedProx, class-balanced sampler, gradient clipping no-op, PPO under-budget: all documented honestly.

4. **Do not double-correct class imbalance** — Loss-level `pos_weight` and batch-level sampler fight each other under non-IID.

5. **More FL rounds ≠ better** — Under severe non-IID, extra FedAvg rounds amplify client drift (LSTM −0.126 macro F1 at 15 vs 5 rounds).

6. **Supervised fixes transfer to DRL** — Profile clustering was blocked for DRL initially (“supervised only” guard); removing it was the headline lever for federated RL.

7. **Reproducibility investment** — Global seeds, structured JSON reports, filename tags (`_clprofile_`, `_avail_iot_seed*`), failure logs for Kaggle debugging.

8. **Windows local dev friction** — PyTorch on Python 3.14 failed; thesis runs target **Python 3.11** + Kaggle GPU.

9. **Scope control for chapter** — UE5 demo uses centralized DQN; federated DRL stays offline-evaluated. Clear separation avoids overclaiming live federated deployment.

---

## 7. Limitations (disclose in thesis)

| Limitation | Honest framing |
|------------|----------------|
| DRL F1 (~0.90) < RF (~0.99) | Different objective: sequential policy + Observe + asymmetric reward vs static classifier |
| Single dataset snapshot (TON-IoT) | No temporal drift or unseen attack-family generalization |
| PPO centralized undertrained at 750k | Not equal budget vs DQN 1M; future work |
| FedProx / sampler / clipping | Tried; did not help on this partition — reported as negative results |
| Rare attack classes | RF recall drops to ~0.93 (ransomware), ~0.95 (mitm) despite 0.996 aggregate F1 |
| Per-client macro on single-class clients | Artefactually low; use **micro-F1** on pooled confusion matrix |
| Local-only DRL beats HFL+DRL on micro-F1 | Expected — no federation constraint; cite as upper bound |
| Fog topology simplified | n_fogs=1–2, round-robin assignment; not full multi-fog production topology |
| Federated DRL not in live twin | Twin loads centralized checkpoint; FL+DRL is offline evaluation contribution |

---

## 8. Important architectural points (for supervisor / defense)

- **One orchestrator, many trainers:** Same HFL loop runs MLP, LSTM, GRU, DQN, A2C, PPO via thin local-trainer interface.
- **Data locality:** Raw flows never leave the client; only weights / policy parameters cross fog/cloud.
- **Train/serve consistency:** Single data bundle for training, offline eval, and MQTT inference.
- **Non-IID by design:** Per-IP partition reflects real IoT heterogeneity (not IID shards).
- **Hierarchical aggregation:** Cloud → fog → clients; sample-weighted FedAvg when clients drop out.
- **DRL as gateway MDP:** Window of flows + Observe action models operational delay/cost.
- **Heterogeneity-aware FL+DRL:** Cohort selection + profile-cluster FedAvg + fog-local augmentation — **no synthetic traffic fabrication**.
- **Operational legibility:** MQTT alerts → UE5 status lights; reproducible JSON audit trail per experiment.

---

## 9. What went into `chapter3_implementation_and_results.tex`

Prior editing sessions ([chapter 3 integration chat](4a68dc25-dbe7-4d60-a648-6404119cc0b1)) merged:

| Section | Content source |
|---------|----------------|
| Platform architecture (5 layers + HFL topology) | Original design + communication cost numbers |
| Dataset / cohorts / realistic_balanced | Phase 4 client stats + Phase 5 selection |
| Centralized baselines + DRL | Phase 1 + THESIS_RESULTS §1–2 |
| HFL supervised + IoT availability | Phase 2–3 |
| Federated sequence models (GRU ceiling) | Phase 4 final_improvement_results |
| Federated DRL + 0.75 ceiling diagnosis | Phase 4 federated_drl_improvements |
| Heterogeneity-aware DRL (3 fixes) + baseline matrix | Phase 5 |
| FedProx negative ablation | Phase 2 sweep |
| Reproducibility envelope | Scripts + seeding work |
| Cross-paradigm summary + best_results_table figure | make_best_results_table.py |
| UE5 twin + MQTT deployment | pfe-iot / sim integration |

**Narrative arc the chapter should follow**

1. Here is the platform.  
2. Here are ceilings (RF, centralized DQN).  
3. Naive federated training breaks under non-IID (macro drop, DRL collapse).  
4. We diagnosed why (metrics + partition inspection).  
5. We ablated fixes (clustering, cohort, augmentation).  
6. HFL+DRL recovers specificity (micro-F1 0.985).  
7. We show negative results too (FedProx).  
8. We deploy centralized DQN in the twin; federated path is evaluated offline.

---

## 9.1 Claims, evidence, and wording for Chapter 3

Use this as a guardrail when converting the results into thesis prose. Each
claim should be backed by an artifact and should avoid overclaiming.

| Claim to make | Evidence | Careful wording |
|---------------|----------|-----------------|
| Centralized DRL is viable for sequential IDS | DQN F1 ≈ 0.899, Observe ≈ 59% | "The DQN agent learned a meaningful sequential policy with deferral behaviour, but did not exceed the static RF ceiling." |
| Per-device non-IID partitioning is the core difficulty | Realistic HFL macro drop, client traffic profile table | "The realistic split intentionally exposes device heterogeneity rather than hiding it through IID shuffling." |
| FedProx was not the right fix | FedProx mean macro F1 below FedAvg and higher variance | "The negative FedProx result suggests the bottleneck is class/profile skew, not only local drift." |
| IoT availability changes the system behaviour | Availability mean±std, high seed variance | "Partial participation introduces instability that full-participation FL experiments understate." |
| Sequence improvements were evidence-driven | Sampler removed, clipping no-op, rounds reverted, clustering/personal heads improved GRU | "The final GRU result came from diagnosing imbalance and aggregation effects, not from blindly increasing capacity." |
| Naive federated DRL collapses | FedAvg+DRL TN=0, FPR=1.0 on final matrix | "A single averaged policy can converge toward an always-malicious detector under extreme class skew." |
| Heterogeneity-aware HFL+DRL is the main contribution | Micro-F1 0.749 → 0.985 and TN 0 → 14,496 | "The proposed fixes recover benign specificity while retaining high attack recall under the federation constraint." |
| The UE5 twin validates integration, not full online FL | Centralized DQN service + MQTT/UE5 demo | "The twin demonstrates the operational deployment path for inference and visualization; online federated policy updates remain future work." |

**Chapter-ready paragraph: implementation motivation**

The implementation began with a centralized sequential IDS because the DRL
environment itself had to be validated before introducing federation. Each
gateway observation was represented as a window of recent TON-IoT flows, and
the agent could either classify immediately or select `Observe` to delay the
decision. This design turns malware detection into a cost-aware decision
process rather than a static row-wise classification task.

**Chapter-ready paragraph: non-IID problem**

After the centralized gateway was working, the same data was partitioned by
`src_ip` to emulate real IoT devices. This exposed the main challenge of the
project: several devices contain only benign or only malicious flows. Under
this setting, a high aggregate score can hide severe client-level failures, and
naive FedAvg can average incompatible local optima into a degenerate global
model.

**Chapter-ready paragraph: why negative results matter**

Several attempted improvements were intentionally retained in the evaluation
because they clarified the failure mechanism. FedProx did not improve the
realistic partition, class-balanced sampling double-corrected the sequence
loss, gradient clipping did not activate at the chosen recurrent scale, and
more FL rounds hurt LSTM under severe heterogeneity. These results support the
final design choice: the system needed heterogeneity-aware aggregation and
training data balancing, not simply more computation.

**Chapter-ready paragraph: final contribution**

The final HFL+DRL configuration combines a more balanced client selection,
profile-clustered policy aggregation, and fog-local minority-class augmentation
during DRL training. Compared with plain FedAvg+DRL, this configuration
recovers true negatives that the naive policy completely loses and raises
pooled micro-F1 from 0.749 to 0.985 on the final `realistic_balanced` cohort.
This result is reported alongside its limitations: local-only DRL remains an
upper bound, and the live digital twin currently deploys centralized inference
rather than online federated policy updates.

---

## 10. Reproduction cheat sheet (Kaggle)

```bash
# Environment
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"

# Phase 2 — HFL modes
python federated/scripts/run_hfl_training.py --modes realistic --seed 42

# Phase 2 — FedProx sweep
python federated/scripts/run_hfl_sweep.py

# Phase 3 — IoT availability (multi-seed)
for s in 42 0 1; do
  python federated/scripts/run_hfl_training.py --modes realistic \
    --availability-profile iot_realistic --seed $s
done

# Phase 4 — Sequence ablation
python federated/scripts/run_phase4_sequence_ablation.py

# Phase 4 — Federated DRL improvements
python federated/scripts/run_phase4_federated_drl_improvements.py \
  --algos drl_dqn --rounds 3 --local-timesteps 50000

# Phase 5 — Full baseline matrix (headline)
python federated/scripts/baselines/run_all.py --device auto --tag thesis

# Figures
python federated/scripts/make_figures.py
python federated/scripts/make_best_results_table.py
python federated/scripts/per_class_breakdown.py
```

**Canonical artifact locations**

| Content | Path |
|---------|------|
| All headline numbers | `reports/THESIS_RESULTS.md` |
| Phase 1 DRL | `reports/phase1/centralized_drl/drl_test_metrics.json` |
| HFL reports | `federated/reports/training_loop_*.json` |
| Baseline matrix | `reports/baselines/all_approaches_summary.{json,md}` |
| Chapter LaTeX | `reports/chapter3_implementation_and_results.tex` |
| This journey doc | `reports/CHAPTER3_IMPLEMENTATION_JOURNEY.md` |

---

## 11. Suggested “contribution” bullets for defense

1. **Unified HFL platform** for supervised and DRL detectors on TON-IoT with per-device non-IID partitions and IoT availability simulation.

2. **Sequential DRL gateway** with Observe action and reward shaping — centralized DQN F1 ≈ 0.899 with interpretable deferral behavior.

3. **Diagnosis of federated DRL failure modes** under extreme class skew — metric artefacts and always-malicious collapse, not merely “low budget.”

4. **Heterogeneity-aware federated DRL** (cohort selection + profile-cluster FedAvg + fog-local augmentation) achieving **micro-F1 0.985** vs 0.749 for plain FedAvg+DRL.

5. **Rigorous negative results** — FedProx, double class-correction sampler, gradient clipping no-op — strengthening credibility.

6. **End-to-end demonstrator** — MQTT + UE5 digital twin with live alert visualization (centralized DQN deployment path).

---

## 12. Open items / future work (optional chapter closing)

- Personalization fine-tune for DRL (3k steps) — wired but disabled in headline ablation; could add +few pp micro-F1.
- FedMADE / FLEKD / SCAFFOLD-style aggregators for partition-aware FL.
- Equalize DRL algo budgets (PPO at 1M steps).
- Live federated DRL in twin (currently offline eval only).
- Cross-dataset and temporal drift evaluation.
- n_fogs > 1 and alternative client-to-fog assignment policies.

---

*Last updated: 2026-06-15 — synthesized from repo artifacts and implementation sessions.*
