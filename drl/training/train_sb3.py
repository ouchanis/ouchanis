"""Train DQN, PPO, A2C via Stable-Baselines3.

Planned implementation:
- build_vec_env for parallel envs if needed (start with DummyVecEnv + single train env).
- hyperparameters from experiments/ or constants aligned with workflow.txt (500k steps, MLP [256,256], gamma=0.99).
- EvalCallback on val_gateway env every N steps; log to reports/drl/.
- save_model under model/drl/<algo>_<timestamp>.zip
"""
