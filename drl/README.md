# Deep reinforcement learning (malware detection policy)

Refactor target for logic currently in `test_rl_env.ipynb`.

## Layout

| Path | Role |
|------|------|
| `env/iot_env.py` | Gymnasium `Env`: gateway, sliding window, actions, rewards, `max_steps`. |
| `training/train_sb3.py` | DQN / PPO / A2C training and callbacks (eval on val env). |
| `evaluation/run_eval.py` | Deterministic policy metrics on test gateway; align metrics with baselines. |

Keep Stable-Baselines3 + Gymnasium as in the notebook.
