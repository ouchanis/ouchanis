# Centralised DRL multi-seed runner

The original chapter table in `drl_test_metrics.json` was exported from
`drl/test_rl_env.ipynb`. Use this script for new seed-based runs instead:

```powershell
python federated/scripts/run_centralized_drl_notebook.py --variant notebook --selection-seed 42 --seeds 123 --algos DQN --tag thesis_seed123
```

For a full 3-seed table:

```powershell
python federated/scripts/run_centralized_drl_notebook.py --variant notebook --selection-seed 42 --seeds 42 123 777 --algos DQN PPO A2C --tag thesis_multiseed
```

Useful faster sanity check:

```powershell
python federated/scripts/run_centralized_drl_notebook.py --variant notebook --selection-seed 42 --seeds 123 --algos DQN --timesteps 5000 --eval-steps 1000 --tag smoke --no-save-models
```

The script writes seed-specific JSON files and, for multi-seed runs, a Markdown
summary under `reports/phase1/centralized_drl/`. It does not overwrite the
existing `drl_test_metrics.json`.

The default `notebook` variant preserves the old notebook-style path as closely
as possible: full-dataset scaling before temporal split, attack-probability
weighted gateway sampling, flattened-window observations, and notebook reward
magnitudes.

The optional `improved` variant is stricter and should be reported separately:

```powershell
python federated/scripts/run_centralized_drl_notebook.py --variant improved --selection-seed 42 --seeds 123 --algos DQN --tag improved_seed123
```

It fits the scaler on the training split only, samples devices uniformly, and
enforces a 3-step observe guard before terminal decisions.
