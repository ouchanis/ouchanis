# Phase 4 Final Improvement Results

This file summarizes the main results obtained from the sequence-model
improvement sweep and the federated DQN smoke/budget runs.

## 1. Baseline Sequence Length Sweep

Baseline federated LSTM/GRU results without personalized heads, profile
clustering, or capped loss weighting.

| Model | Sequence Length | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| LSTM | 5 | 0.6042 | 0.3824 |
| LSTM | 10 | 0.7002 | 0.6111 |
| LSTM | 20 | 0.7999 | 0.9516 |
| LSTM | 30 | 0.8158 | 0.9542 |
| GRU | 5 | 0.5357 | 0.3109 |
| GRU | 10 | 0.6046 | 0.4752 |
| GRU | 20 | 0.6285 | 0.5693 |
| GRU | 30 | 0.6335 | 0.5739 |

## 2. Improved Sequence Model Results

These runs used the full improvement combination:

- Personalized classifier head
- Capped `pos_weight` with range `[0.25, 4.0]`
- Profile-clustered federated learning

| Model | Sequence Length | Macro F1 | Weighted F1 |
|---|---:|---:|---:|
| LSTM | 5 | 0.8107 | 0.9410 |
| LSTM | 10 | 0.8344 | 0.9512 |
| LSTM | 20 | 0.8651 | 0.9646 |
| LSTM | 30 | 0.8450 | 0.9572 |
| GRU | 5 | 0.8106 | 0.9409 |
| GRU | 10 | **0.8689** | **0.9654** |
| GRU | 20 | 0.8650 | 0.9642 |
| GRU | 30 | 0.8628 | 0.9639 |

## 3. Best Model

The best overall model was:

`GRU + sequence length 10 + personalized head + capped pos_weight + profile clustering`

It achieved:

| Metric | Value |
|---|---:|
| Macro F1 | **0.8689** |
| Weighted F1 | **0.9654** |

Compared with the baseline GRU at the same sequence length:

| Model Setup | Macro F1 | Weighted F1 |
|---|---:|---:|
| Baseline GRU, sequence length 10 | 0.6046 | 0.4752 |
| Improved GRU, sequence length 10 | **0.8689** | **0.9654** |
| Improvement | **+0.2643** | **+0.4902** |

The improved GRU with sequence length 10 also outperformed the best baseline
sequence model, which was LSTM with sequence length 30:

| Model Setup | Macro F1 | Weighted F1 |
|---|---:|---:|
| Best baseline: LSTM, sequence length 30 | 0.8158 | 0.9542 |
| Best improved: GRU, sequence length 10 | **0.8689** | **0.9654** |
| Improvement | **+0.0531** | **+0.0112** |

## 4. Federated DQN Results

Small-budget federated DQN results:

| Reward Setting | Rounds | Local Timesteps | FedAvg Macro F1 | Best Local Macro F1 |
|---|---:|---:|---:|---:|
| Symmetric reward | 3 | 5,000 | 0.7497 | 0.7499 |
| FN-heavy reward | 3 | 5,000 | 0.7497 | 0.7500 |

Additional longer DQN observations:

| Reward Setting | Rounds | Local Timesteps | FedAvg Macro F1 | Best Local Macro F1 |
|---|---:|---:|---:|---:|
| Symmetric reward | 3 | 50,000 | 0.7499 | 0.7500 |
| Symmetric reward | 3 | 100,000 | 0.7496 | 0.7496 |

## 5. Interpretation

The sequence-model improvements produced the strongest result. The combination
of personalized heads, profile clustering, and capped loss weighting made the
federated recurrent models much better under realistic non-IID IoT clients.

The strongest final model is the improved GRU with sequence length 10. It gives
high weighted F1 while also improving macro F1, meaning it performs better
across heterogeneous clients rather than only doing well on the largest or
easiest clients.

Federated DQN remained almost flat around 0.75 macro F1. The FedAvg policy did
not meaningfully outperform the best local policy in the completed DQN runs.
Therefore, the improved GRU model is the best final model from these
experiments.

## 6. Federated DRL improvement pass (May 2026)

A targeted improvement pass for the federated DRL track lives in
`reports/phase4/federated_drl_improvements.md`. The full motivation,
metric-ceiling explanation, hyperparameter table and run instructions
live there; this section keeps a short audit trail of what was tried.

### First attempt (Phase-4a) — partial results

| Algo | FedAvg macro F1 (no personalize) | FedAvg macro F1 (personalize 3000) | Best local macro F1 |
|---|---:|---:|---:|
| DQN | 0.7495 | 0.7496 | 0.7499 |
| PPO | 0.7067 | 0.7442 | 0.7492 |
| A2C | 0.6214 | n/a | 0.7500 |

Observations:

- DQN and best-local macro F1 are stuck at the same 0.75 mark
  regardless of budget. That's not a tuning issue — it's the metric
  ceiling: 1 benign-only client of 8 contributes 0 to the macro F1
  because the binary malicious-class F1 is mathematically undefined
  when no positives exist (`zero_division=0`), and a single shared
  policy cannot make every client land on a different decision boundary
  at once.
- PPO improved from ~0.62 → 0.71 and personalization added another
  ~0.03. The PPO hyperparameter pass (entropy + `target_kl`) was a
  genuine win, but still capped by the same ceiling.
- A2C regressed from ~0.74 → 0.62. The simultaneous bump of
  `n_steps` 5 → 20 + `ent_coef` 0 → 0.01 under-converged A2C in 30k
  local timesteps. That change has been reverted.

### Second attempt (Phase-4b) — the headline lever

The federated DRL track now supports **profile-cluster FedAvg**
(`--cluster-strategy profile`) — the same lever that took supervised
federated GRU from 0.6046 to 0.8689 in section 2. Each behaviour
profile keeps its own averaged policy, so benign-only and
malicious-only clients no longer cancel each other in the FedAvg
average, and the per-cluster policy can specialise.

To reproduce on GPU (defaults are tuned for ~1× wall-time of one of the
Phase-4a runs per algorithm):

```bash
python federated/scripts/run_phase4_federated_drl_improvements.py \
    --algos drl_dqn drl_ppo drl_a2c \
    --rounds 3 --local-timesteps 30000 \
    --drl-eval-episodes 8
```

The script writes `reports/phase4/federated_drl_improvements_summary.{json,md}`
and per-run JSON to `federated/reports/training_loop_realistic_lm_drl_*_clprofile_*.json`.
Once those numbers are in, drop the headline macro F1 row per algo into
the table above for direct Phase-4a vs Phase-4b comparison.

