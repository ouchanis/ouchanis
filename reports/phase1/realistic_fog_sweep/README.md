# Realistic Non-IID Sweep (Reward-Shaping Ablation, 2 fogs)

## What this is
A reward-shaping **ablation** run on the `realistic` non-IID partition, with
the selected clients split round-robin into 2 fogs. Each fog trains its own
DRL agent on its own clients' training streams.

## Files
- `phase1_drl_summary.json` — aggregated table across all sweep runs
  (one row per algo × fog × reward_config).
- `drl_gateway_after_hfl_sweep_*_i0_fp2_fn2_obs0.1.json` — symmetric reward
- `drl_gateway_after_hfl_sweep_*_i1_fp1_fn4_obs0.1.json` — recall-prioritizing
- `drl_gateway_after_hfl_sweep_*_i2_fp4_fn1_obs0.1.json` — false-alarm-avoiding
- `drl_gateway_after_hfl_sweep_*_i3_fp1_fn4_obs0.2.json` — recall + costlier Observe
- `drl_gateway_after_hfl_sweep_*_i4_fp1_fn4_obs0.05.json` — recall + cheap Observe

## How to read
- Each fog's `val_classification_metrics` block carries `counts`,
  `precision`, `recall`, `f1`, `fpr`, `mean_observe_before_decision`.
- Compare across reward configs to see **what shape the reward gives the
  agent** under the same partition.

## Key observations (also in `THESIS_NOTES.md` §2 and §3)

- **Fog 0**: with the right reward (e.g. i1, i3, i4), all algorithms reach
  near-perfect F1. A2C is the most consistent across configs.
- **Fog 1**: collapses to "always Malicious" regardless of reward config
  (TN ≈ 0, FPR = 1.0, F1 ≈ 0.857). This is a **non-IID training data
  problem**, not a reward problem.

## Caveats
- Sweep used **25k steps per fog per algo** — sized for ranking, not for
  reporting absolute SOTA-style numbers.
- The fog 1 collapse is reproduced even at 500k steps in
  `../realistic_long_run/`, confirming it is partition-induced.
