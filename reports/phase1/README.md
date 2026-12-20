# Phase 1 — Centralized DRL IDS Artifacts (TON-IoT)

This folder pins all Phase 1 deliverables so they survive notebook restarts /
Kaggle session loss / repo refactors. Do **not** delete these files; they
back the thesis numbers.

## Structure

```
reports/phase1/
├── README.md                       # this file
├── THESIS_NOTES.md                 # key findings to cite in the thesis
├── centralized_drl/                # MAIN PHASE 1 RESULT (from notebook)
│   ├── drl_test_metrics.json
│   └── README.md
├── realistic_fog_sweep/            # ablation + non-IID stress test
│   ├── drl_gateway_after_hfl_sweep_*.json   (5 reward configs)
│   ├── phase1_drl_summary.json
│   └── README.md
└── realistic_long_run/             # confirms collapse is not a training-time bug
    ├── drl_gateway_after_hfl_long_*.json
    └── README.md
```

## How to use

- **Headline Phase 1 result**: `centralized_drl/drl_test_metrics.json`
  (DQN F1≈0.90, A2C F1≈0.88, balanced multi-device gateway).
- **Reward shaping ablation**: `realistic_fog_sweep/phase1_drl_summary.json`
  + the 5 raw sweep JSONs.
- **Non-IID stress test (motivates Phase 2)**: `realistic_long_run/...`
  shows fog 1 stays collapsed to "always Malicious" even at 500k steps.

See `THESIS_NOTES.md` for the talking points each artifact supports.
