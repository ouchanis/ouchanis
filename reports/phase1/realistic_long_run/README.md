# Realistic Non-IID Long Run (Stress Test, 2 fogs, 500k steps)

## What this is
A **long** training run on the same `realistic` 2-fog partition used by
`../realistic_fog_sweep/`, with the FP-heavy reward config
(`fp=4, fn=1, obs=0.1`) and **PPO at 500,000 timesteps per fog**.

The purpose is to falsify the "fog 1 just needs more training" hypothesis.

## Files
- `drl_gateway_after_hfl_long_*_phase1_final_realistic_algoPPO_ts500000_fp4_fn1_obs0.1_seed42.json`

## Headline observation (also in `THESIS_NOTES.md` §3)

- **Fog 0** (PPO, 500k): perfect — TP=24993, TN=8307, FP=0, FN=0,
  F1=1.0, FPR=0. Confirms the algorithm + reward + state design are correct.
- **Fog 1** (PPO, 500k): identical collapse to the 25k sweep — TN=0,
  FP=8241, recall ≈ 0.998, FPR = 1.0, F1 ≈ 0.857.

## Why this matters

If the issue were exploration / training time, fog 1's metrics would have
improved between 25k and 500k. They did not. Therefore the failure is in
the **training data distribution assigned to fog 1**, not in the agent.

This is the **strongest motivation** in Phase 1 for moving to federated
aggregation in Phase 2: a per-fog isolated DRL agent cannot learn a class
it has effectively never seen, but a federated update from
benign-rich peers can fix this without sharing raw data.
