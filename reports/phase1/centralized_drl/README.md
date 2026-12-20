# Centralized DRL — Notebook Results (Phase 1 main result)

## File
- `drl_test_metrics.json` — produced by `drl/test_rl_env.ipynb`
  (or its current equivalent), Section 13 export.

## Setup at a glance
- **Device pool**: balanced selection across 3 profiles
  (`attacker`, `mixed`, `benign`), `N_PER_PROFILE = 3` → ~9 devices.
- **Gateway**: uniform sampling (no attack-probability bias during training).
- **Env**: sliding window = 10, 3 actions (`Benign / Malicious / Observe`),
  `min_observe = 3`. Reward = `+1` correct, `−2` wrong, `−0.1` Observe.
- **Splits**: per-device temporal 70/15/15, scaler fit on training only.
- **Eval**: deterministic rollout on the **test gateway**, 10,000 env steps.

## Headline numbers (from `drl_test_metrics.json`)

| Algorithm | Steps   | Accuracy | Precision | Recall | F1    | FPR   |
|-----------|--------:|---------:|----------:|-------:|------:|------:|
| **DQN**   | 1,000,000 | 0.906   | 0.864     | 0.936  | 0.899 | 0.118 |
| **A2C**   |   750,000 | 0.887   | 0.858     | 0.912  | 0.884 | 0.135 |
| PPO       |   750,000 | 0.700   | 0.910     | 0.568  | 0.699 | 0.089 |

Action distribution (action 2 = Observe) confirms the agent **uses the
Observe action meaningfully** (≈ 50–60% of actions across DQN/A2C).

## Why this is the Phase 1 main result
- It is **centralized DRL**, exactly what the literature review's Phase 1
  recommends.
- Device pool is balanced → it isolates "does DRL learn?" from
  "does the data partition allow learning?".
- Test-set evaluation, not val-set, so generalization claim is fair.

For reward-shaping ablations, see `../realistic_fog_sweep/`.
For the non-IID stress test, see `../realistic_long_run/`.
