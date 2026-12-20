# Phase 1 — Thesis Notes (TON-IoT, Centralized DRL IDS)

This document distills the **defensible findings** from Phase 1 experiments and
maps each one to the artifact that backs it. Use these as section anchors in
the thesis and as figure captions.

---

## 1) Centralized DRL learns sequential IDS on TON-IoT

**Artifact:** `centralized_drl/drl_test_metrics.json`

- Setup: balanced device pool (attacker / mixed / benign profiles, 9 devices),
  uniform gateway sampling, sliding window = 10 flows, 3 actions
  (`Benign / Malicious / Observe`), `min_observe = 3`, train-only scaling,
  per-device 70/15/15 temporal split, deterministic test-set rollout
  (10,000 steps).
- Reward: `+1` correct, `−2` wrong, `−0.1` Observe (asymmetric 2:1 wrong/correct).

| Algorithm | Steps  | Accuracy | Precision | Recall | F1     | FPR   |
|-----------|--------|---------:|----------:|-------:|-------:|------:|
| **DQN**   | 1,000k | 0.906    | 0.864     | 0.936  | 0.899  | 0.118 |
| **A2C**   |   750k | 0.887    | 0.858     | 0.912  | 0.884  | 0.135 |
| PPO       |   750k | 0.700    | 0.910     | 0.568  | 0.699  | 0.089 |

Talking points:

- DQN/A2C **converge to operational-grade detectors** (F1 ≈ 0.88–0.90).
- Action distribution shows the agent uses `Observe` meaningfully
  (~50–60% of actions are Observe before classifying).
- PPO underperforms at this budget — likely needs longer training
  or a different exploration/entropy setting; honest finding to discuss.

---

## 2) Reward shaping matters (ablation)

**Artifact:** `realistic_fog_sweep/phase1_drl_summary.json`
(plus the 5 raw `..._sweep_..._i{0..4}_*.json`)

5 reward configs run with PPO/DQN/A2C across 2 fogs in the `realistic`
non-IID split (25k steps per fog per algo, ranking-only sweep):

| Index | FP penalty | FN penalty | Observe cost | Purpose                |
|-------|-----------:|-----------:|-------------:|------------------------|
| i0    | 2.0        | 2.0        | 0.10         | Symmetric baseline     |
| i1    | 1.0        | 4.0        | 0.10         | Recall-prioritizing    |
| i2    | 4.0        | 1.0        | 0.10         | False-alarm-avoiding   |
| i3    | 1.0        | 4.0        | 0.20         | Recall + faster decisions |
| i4    | 1.0        | 4.0        | 0.05         | Recall + cheap Observe |

Talking points:

- On the **better-balanced fog (fog 0)**, several configs reach F1 ≈ 1.0
  (e.g. `i1` PPO/DQN, `i3`/`i4` PPO/DQN/A2C), confirming the agent **can**
  exploit a strong reward signal under sufficient class diversity.
- A2C consistently produces the best **balanced** behavior (F1 ≈ 0.95–0.998
  with FPR ≤ ~0.03) across multiple reward configs.
- Heavier FN penalty (i1, i3, i4) reliably drives recall to ~1.0.
- Heavier FP penalty (i2) does **not** rescue the imbalanced fog
  (see point 3) — reward shaping alone is insufficient when training
  distribution lacks negative-class signal.

---

## 3) Non-IID per-fog split induces policy collapse (motivates Phase 2)

**Artifacts:**
- `realistic_fog_sweep/...sweep_..._fp4_fn1_obs0.1.json`
  (any `realistic` sweep report with `fog_id == 1`)
- `realistic_long_run/drl_gateway_after_hfl_long_..._ts500000_fp4_fn1_obs0.1.json`

Setup: 8 selected clients (`mode=realistic`) split round-robin into 2 fogs;
each fog trains its own DRL agent on its own client pool.

Observed pattern on **fog 1** across all 5 reward configs and at both 25k and
500k training steps:

```
TP > 0,  FP > 0,  TN ≈ 0,  FN ≈ 0
→ recall ≈ 1.0,  FPR = 1.0,  precision ≈ 0.75,  F1 ≈ 0.857
```

Interpretation:

- Fog 1's **training distribution lacks benign windows** (its assigned
  clients are predominantly attack-heavy after the round-robin split),
  so the agent has no signal to learn benign behavior.
- The collapse is **identical at 25k and 500k steps** → not a training-time
  bug; it's a **data distribution / partitioning issue**.
- Even a heavy FP penalty (×4 vs FN) cannot recover, because the loss is
  computed on training rollouts that contain almost no benign windows.

Thesis framing:

> "Per-fog DRL agents trained under realistic non-IID partitions can collapse
> to trivial 'always-Malicious' policies when their local data distribution
> lacks one class. This failure mode is a property of the **partition**, not
> the algorithm or the training budget, and motivates a federated approach
> (Phase 2) where information from benign-rich clients can correct local
> agents through aggregation."

---

## 4) Engineering + reproducibility contributions

- `federated/drl_gateway/env.py` — sequential IDS Gym env with sliding window,
  device one-hot, fill-ratio scalar, `Observe` action, configurable
  `GatewayRewardConfig`.
- `federated/drl_gateway/evaluate.py` — offline policy evaluation producing
  TP/TN/FP/FN, precision, recall, F1, **FPR**, mean Observe-before-decision.
- `federated/scripts/run_drl_sweep.py` + `run_drl_longrun.py` —
  reproducible reward ablations and final long runs.
- `federated/scripts/summarize_drl_reports.py` —
  aggregates raw run reports into a single thesis-friendly table.
- `run_phase1.sh` / `run_phase1_long.sh` —
  one-command runners (Kaggle/Colab-friendly) for Phase 1 experiments.

---

## 5) Limitations to acknowledge in the thesis

- PPO undertrained at 750k under our reward shaping; not directly comparable
  to DQN at 1M. Future work: equalize budget and seeds.
- Fog count = 2 with round-robin client assignment is a simplification of
  real fog topologies; we did not vary `n_fogs` or assignment policies.
- Only window-majority labels were used; pessimistic (`any-malicious`)
  labeling was not benchmarked.
- The dataset is a single TON-IoT snapshot; no temporal drift / unseen attack
  family evaluation in Phase 1.

---

## 6) What this Phase justifies for Phase 2 (federated)

1. The **realistic per-fog collapse** proves a centralized DRL agent
   trained per-fog is not a viable IoT deployment mode, and **federated
   aggregation is needed** to share information across heterogeneous devices.
2. The **balanced centralized result** sets the upper bound (F1 ≈ 0.90)
   that Phase 2 federated configurations should be benchmarked against.
3. Reward shaping ablation results give a **fixed reward template**
   (e.g. `fp=1, fn=4, obs=0.1`) so Phase 2 can vary aggregation strategy
   only, not reward, keeping the experiment scientifically clean.
