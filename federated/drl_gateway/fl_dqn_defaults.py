"""Shared defaults for **federated** DQN (FedAvg on policy) — keep train/eval architectures aligned."""

from __future__ import annotations

from federated.drl_gateway.env import GatewayRewardConfig

# Same width as ``train_sb3_for_fog_clients`` fog DRL for capacity parity on GPU runs.
NET_ARCH: list[int] = [256, 256]


def default_fl_reward_config() -> GatewayRewardConfig:
    """Recall-oriented shaping: missed malware (FN) costs more than false alarms (FP).

    Slightly lower ``observe_cost`` than the symmetric legacy (-0.1) encourages
    gathering context without starving the terminal classify actions.
    """
    return GatewayRewardConfig(
        correct_reward=1.0,
        false_positive_penalty=2.0,
        false_negative_penalty=4.0,
        observe_cost=0.08,
    )


def sb3_algo_from_local_model(local_model: str) -> str:
    """Map ``--local-model drl_*`` to Stable-Baselines3 algorithm name."""
    m = str(local_model).lower().strip()
    if m == "drl_dqn":
        return "DQN"
    if m == "drl_ppo":
        return "PPO"
    if m == "drl_a2c":
        return "A2C"
    raise ValueError(
        f"local_model {local_model!r} is not a federated DRL tag "
        "(expected drl_dqn, drl_ppo, or drl_a2c)."
    )
