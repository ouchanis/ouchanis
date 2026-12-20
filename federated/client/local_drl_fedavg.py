"""Per-client SB3 RL (DQN / PPO / A2C) for federated RL with FedAvg on **policy** weights only.

Random Forest and other non-parametric baselines are out of scope (no ``state_dict``
to average). Uses a **padded device one-hot** in :class:`~federated.drl_gateway.env.IoTEnv`
so every client shares the same observation dimension and actor heads are compatible.

Phase-4 federated DRL improvement pass (May 2026)
-------------------------------------------------
Vanilla FedAvg on RL policy weights is well-known to be unstable on non-IID
data — averaging Q-functions / actor heads trained on heterogeneous reward
distributions produces a global policy that is rarely better than the best
local one (see ``reports/phase4/final_improvement_results.md`` baseline).

The presets below were tuned for the Phase-4 federated DRL improvement sweep:

- **Round-aware schedules**: on rounds with a global init we shrink the
  learning rate (and DQN exploration) so the FedAvg solution is gently
  refined rather than overwritten. Fresh rounds keep aggressive exploration.
- **DQN**: switch from hard target updates to **soft Polyak updates**
  (``tau=0.005``, ``target_update_interval=1``) — much smoother target
  bootstraps under non-IID client drift. Larger batch and multi-step
  gradient updates per env step.
- **PPO**: non-zero ``ent_coef`` (avoids action-distribution collapse after
  FedAvg averaging) plus ``target_kl`` (early-stops the policy update when
  the local policy drifts too far from the FedAvg init in one round).
- **A2C**: bump ``n_steps`` from 5 to 20 (5-step returns are too noisy on
  this gateway env) and add a small entropy bonus.

Phase-5 single-class client mitigation (Jun 2026)
-------------------------------------------------
On the realistic per-IP cohort, the auto-selected 8 clients are dominated by
**single-class** devices: 5 of them stream 100% malicious traffic, 1 of them
streams 100% benign, and only 2 are mixed (one heavily skewed at 99.86%
attacks). The locally optimal policy for a one-class client is degenerate
(``always classify malicious`` or ``always classify benign``), and FedAvg
averaging of ~6 such degenerate policies wipes out the signal from the 2
mixed clients — that is the structural reason HFL+DRL underperforms the
centralized DRL baseline on this cohort, *not* a bug in the aggregator.

The mitigation added here is **fog-shared minority-class augmentation**: when
an upstream caller passes ``augment_train_pool`` (typically the rest of the
fog's clients' train splits) and ``augment_target_minority_frac > 0``, the
focal client's local gateway gets a *second* :class:`IoTDevice` that streams a
stratified blend of flows drawn from the augment pool. The federated
client-slot one-hot in ``IoTEnv`` is unchanged (always set to the focal
slot), so the FedAvg contract is preserved end-to-end — only the *training
distribution* the SB3 agent sees becomes balanced enough for non-degenerate
Q-values / actor logits to emerge. Eval is untouched (each client still
evaluates on its own val/test split).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from federated.drl_gateway.env import GatewayRewardConfig, IoTEnv, build_gateway_pool
from federated.drl_gateway.fl_dqn_defaults import NET_ARCH, default_fl_reward_config, sb3_algo_from_local_model


def build_minority_augmented_train_data(
    *,
    focal_client_id: str,
    focal_df: pd.DataFrame,
    augment_train_pool: Dict[str, pd.DataFrame],
    target_minority_frac: float = 0.4,
    max_augment_rows: int = 5000,
    seed: int = 0,
) -> Optional[pd.DataFrame]:
    """Copy other clients' rows into the focal client's training buffer.

    When the pool is the focal client's fog, those rows already sit on that
    fog gateway. The copy does not send them to another fog or to the cloud.
    This is intra-fog pooling. It is not a statement that no data moves, and
    device-level locality is not a goal of this function. M1 only changes
    which clients are selected. M2 only changes which parameter vectors are
    averaged.

    Returns ``None`` when the focal client is already balanced enough (its
    minority fraction >= ``target_minority_frac``) or when the augment pool
    has nothing usable. The returned frame is meant to be wrapped in a
    *second* :class:`~federated.drl_gateway.env.IoTDevice` and added to the
    focal client's local gateway alongside the original one — see
    :func:`train_one_client_sb3_fedavg`. The federated client-slot one-hot in
    :class:`~federated.drl_gateway.env.IoTEnv` continues to mark the *focal*
    client regardless of which IoTDevice's flow the gateway samples, so this
    augmentation does not break FedAvg (the policy is still attributed to
    the focal client; only its training stream is rebalanced).
    """
    if augment_train_pool is None:
        return None
    if "label" not in focal_df.columns:
        return None
    target = float(target_minority_frac)
    if target <= 0.0:
        return None
    if target >= 1.0:
        target = 0.5
    n_focal = int(len(focal_df))
    if n_focal == 0:
        return None
    n_pos = int(focal_df["label"].sum())
    n_neg = n_focal - n_pos
    if n_pos > 0 and n_neg > 0:
        focal_minority_frac = float(min(n_pos, n_neg)) / float(n_focal)
        if focal_minority_frac >= target:
            return None
        focal_minority_class = 0 if n_pos >= n_neg else 1
    elif n_pos == 0:
        focal_minority_class = 1
    elif n_neg == 0:
        focal_minority_class = 0
    else:
        return None

    pool_frames: List[pd.DataFrame] = []
    for cid, df in augment_train_pool.items():
        if cid == focal_client_id:
            continue
        if not isinstance(df, pd.DataFrame) or "label" not in df.columns or len(df) == 0:
            continue
        pool_frames.append(df)
    if not pool_frames:
        return None
    pool = pd.concat(pool_frames, ignore_index=True)
    if "src_ip" in pool.columns:
        pool = pool.drop(columns=["src_ip"], errors="ignore")
    minority_pool = pool[pool["label"] == focal_minority_class]
    majority_pool = pool[pool["label"] != focal_minority_class]
    if len(minority_pool) == 0:
        return None

    rng = np.random.default_rng(int(seed))
    cap = max(1, int(max_augment_rows))
    if target >= 1.0:
        target = 0.5
    minority_share = max(0.05, min(0.95, target))
    majority_share = 1.0 - minority_share

    n_min_take = min(len(minority_pool), max(1, int(cap * minority_share)))
    n_maj_take = min(len(majority_pool), max(0, int(cap * majority_share)))
    if n_min_take == 0:
        return None

    pick_min_idx = rng.choice(len(minority_pool), size=n_min_take, replace=False)
    minority_sample = minority_pool.iloc[pick_min_idx]

    if n_maj_take > 0:
        pick_maj_idx = rng.choice(len(majority_pool), size=n_maj_take, replace=False)
        majority_sample = majority_pool.iloc[pick_maj_idx]
        out = pd.concat([minority_sample, majority_sample], ignore_index=True)
    else:
        out = minority_sample.reset_index(drop=True)

    if len(out) == 0:
        return None
    perm = rng.permutation(len(out))
    return out.iloc[perm].reset_index(drop=True)


def train_one_client_sb3_fedavg(
    client_id: str,
    device_data_train: Dict[str, Any],
    device_meta: Dict[str, Dict[str, Any]],
    feature_cols: List[str],
    *,
    algo: str,
    client_slot: int,
    n_client_slots: int,
    initial_policy_state_dict: Optional[Dict[str, Any]],
    device: str,
    seed: int,
    total_timesteps: int = 12_000,
    window_size: int = 10,
    max_steps_episode: int = 2000,
    reward_config: Optional[GatewayRewardConfig] = None,
    augment_train_pool: Optional[Dict[str, Any]] = None,
    augment_target_minority_frac: float = 0.0,
    augment_max_rows: int = 5000,
    prox_mu: float = 0.0,
) -> Dict[str, Any]:
    """Train one SB3 algorithm on a client's train split; return **policy** ``state_dict`` for FedAvg.

    Hyperparameters are Phase-4-tuned and round-aware: when
    ``initial_policy_state_dict`` is provided (round > 1 in the federated
    loop), schedules are shrunk so the FedAvg init is gently refined rather
    than overwritten by aggressive fresh-start exploration / learning rates.

    ``augment_train_pool`` + ``augment_target_minority_frac`` enable the
    Phase-5 single-class client mitigation. When the focal client is one-class
    (or skewed below the target minority fraction), the gateway is given a
    *second* :class:`~federated.drl_gateway.env.IoTDevice` built from a
    stratified blend of the augment pool's flows (typically the rest of the
    fog's clients). The federated client-slot one-hot in
    :class:`~federated.drl_gateway.env.IoTEnv` continues to mark the focal
    slot regardless of which IoTDevice produced the flow, so the FedAvg
    contract upstream is unchanged — only the local training distribution
    becomes diverse enough for non-degenerate Q-values / actor logits.
    """
    try:
        from stable_baselines3 import A2C, DQN, PPO
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "Federated DRL requires stable-baselines3. Install: pip install stable-baselines3"
        ) from e

    algo_u = str(algo).upper().strip()
    if algo_u not in {"DQN", "PPO", "A2C"}:
        raise ValueError(f"algo must be DQN, PPO, or A2C, got {algo!r}")

    if client_id not in device_data_train:
        raise KeyError(f"Missing train data for client {client_id!r}")

    augment_used = False
    augment_n_rows = 0
    augment_minority_frac_in_focal = float("nan")
    train_data_for_pool: Dict[str, Any] = dict(device_data_train)
    train_meta_for_pool: Dict[str, Dict[str, Any]] = dict(device_meta)
    train_client_order: List[str] = [client_id]
    if augment_train_pool is not None and float(augment_target_minority_frac) > 0.0:
        focal_df = device_data_train[client_id]
        try:
            n_focal = int(len(focal_df))
            if n_focal > 0:
                n_pos = int(focal_df["label"].sum())
                n_neg = n_focal - n_pos
                augment_minority_frac_in_focal = (
                    float(min(n_pos, n_neg)) / float(n_focal) if n_focal > 0 else 0.0
                )
        except Exception:
            augment_minority_frac_in_focal = float("nan")
        aug_df = build_minority_augmented_train_data(
            focal_client_id=client_id,
            focal_df=focal_df,
            augment_train_pool=augment_train_pool,
            target_minority_frac=float(augment_target_minority_frac),
            max_augment_rows=int(augment_max_rows),
            seed=int(seed),
        )
        if aug_df is not None and len(aug_df) > 0:
            aug_id = f"__augment_for_{client_id}__"
            train_data_for_pool[aug_id] = aug_df
            train_meta_for_pool[aug_id] = {
                "name": f"AugmentPool_for_{client_id}",
                "attack_prob": float(aug_df["label"].mean())
                if "label" in aug_df.columns
                else 0.5,
            }
            train_client_order.append(aug_id)
            augment_used = True
            augment_n_rows = int(len(aug_df))

    _devices, gw = build_gateway_pool(
        train_data_for_pool,
        list(train_client_order),
        train_meta_for_pool,
        weighted=False,
    )
    rc = reward_config if reward_config is not None else default_fl_reward_config()
    env = IoTEnv(
        gw,
        window_size=int(window_size),
        max_steps=int(max_steps_episode),
        feature_cols=list(feature_cols),
        reward_config=rc,
        federated_device_oh_pad=int(n_client_slots),
        federated_client_slot=int(client_slot),
    )

    ts = int(total_timesteps)
    policy_kw = {"net_arch": list(NET_ARCH)}
    continuing = initial_policy_state_dict is not None
    base: Dict[str, Any] = dict(
        policy="MlpPolicy",
        env=env,
        verbose=0,
        seed=int(seed),
        device=str(device),
        policy_kwargs=policy_kw,
        gamma=0.99,
    )

    if algo_u == "DQN":
        exploration_fraction = 0.18 if continuing else 0.55
        exploration_final_eps = 0.04 if continuing else 0.08
        learning_rate = 2e-4 if continuing else 5e-4
        learning_starts = int(max(800, min(ts // 8, 10_000)))
        buffer_cap = max(120_000, ts * 8)
        model = DQN(
            learning_rate=learning_rate,
            buffer_size=min(200_000, buffer_cap),
            learning_starts=learning_starts,
            batch_size=256,
            tau=0.005,
            target_update_interval=1,
            train_freq=4,
            gradient_steps=2,
            exploration_fraction=exploration_fraction,
            exploration_final_eps=exploration_final_eps,
            max_grad_norm=10.0,
            **base,
        )
        if initial_policy_state_dict is not None:
            model.policy.load_state_dict(initial_policy_state_dict, strict=True)
            model.q_net_target.load_state_dict(model.q_net.state_dict())
    elif algo_u == "PPO":
        # Rollout length scales with local budget; cap so we get multiple
        # PPO updates per FL round even on small client budgets.
        n_steps = min(1024, max(256, ts // 4))
        if n_steps > ts:
            n_steps = max(64, min(ts, 256))
        batch_size = min(256, int(n_steps))
        # Round-aware: shrink LR and entropy when refining a FedAvg init.
        learning_rate = 1e-4 if continuing else 3e-4
        ent_coef = 0.005 if continuing else 0.01
        model = PPO(
            learning_rate=learning_rate,
            n_steps=int(n_steps),
            batch_size=int(batch_size),
            n_epochs=10,
            gae_lambda=0.95,
            clip_range=0.2,
            clip_range_vf=0.2,
            ent_coef=ent_coef,
            vf_coef=0.5,
            target_kl=0.05,
            max_grad_norm=0.5,
            **base,
        )
        if initial_policy_state_dict is not None:
            model.policy.load_state_dict(initial_policy_state_dict, strict=True)
    else:  # A2C
        # Phase-4 follow-up: an earlier pass tried (n_steps=20, gae_lambda=0.95,
        # ent_coef=0.01). That combination regressed federated A2C macro F1
        # from ~0.74 to ~0.62 because A2C did not converge in 30k local
        # timesteps with the extra exploration on this discrete-action env.
        # Reverted to the proven 5-step / gae=1.0 / no-entropy baseline; only
        # the continuing-round LR shrink is kept.
        learning_rate = 3e-4 if continuing else 7e-4
        model = A2C(
            learning_rate=learning_rate,
            n_steps=5,
            gae_lambda=1.0,
            ent_coef=0.0,
            vf_coef=0.5,
            max_grad_norm=0.5,
            **base,
        )
        if initial_policy_state_dict is not None:
            model.policy.load_state_dict(initial_policy_state_dict, strict=True)

    from federated.runtime import progress_bar_enabled

    progress_bar = progress_bar_enabled()
    from federated.aggregation.fedprox import attach_proximal_penalty

    attach_proximal_penalty(model, initial_policy_state_dict, float(prox_mu))
    model.learn(total_timesteps=int(total_timesteps), progress_bar=progress_bar)

    policy_sd = {k: v.detach().cpu().clone() for k, v in model.policy.state_dict().items()}
    n_rows = int(len(device_data_train[client_id]))
    return {
        "client_id": client_id,
        "state_dict": policy_sd,
        "n_train_samples": max(n_rows, 1),
        "algo": algo_u,
        "augment_used": bool(augment_used),
        "augment_n_rows": int(augment_n_rows),
        "augment_minority_frac_in_focal": (
            float(augment_minority_frac_in_focal)
            if augment_minority_frac_in_focal == augment_minority_frac_in_focal  # NaN guard
            else None
        ),
        "prox_mu": float(prox_mu) if initial_policy_state_dict is not None else 0.0,
    }


def train_one_client_dqn_fedavg(
    client_id: str,
    device_data_train: Dict[str, Any],
    device_meta: Dict[str, Dict[str, Any]],
    feature_cols: List[str],
    *,
    client_slot: int,
    n_client_slots: int,
    initial_policy_state_dict: Optional[Dict[str, Any]],
    device: str,
    seed: int,
    total_timesteps: int = 12_000,
    window_size: int = 10,
    max_steps_episode: int = 2000,
    reward_config: Optional[GatewayRewardConfig] = None,
    augment_train_pool: Optional[Dict[str, Any]] = None,
    augment_target_minority_frac: float = 0.0,
    augment_max_rows: int = 5000,
) -> Dict[str, Any]:
    """Backward-compatible alias for :func:`train_one_client_sb3_fedavg` with ``algo='DQN'``."""
    return train_one_client_sb3_fedavg(
        client_id,
        device_data_train,
        device_meta,
        feature_cols,
        algo="DQN",
        client_slot=client_slot,
        n_client_slots=n_client_slots,
        initial_policy_state_dict=initial_policy_state_dict,
        device=device,
        seed=seed,
        total_timesteps=total_timesteps,
        window_size=window_size,
        max_steps_episode=max_steps_episode,
        reward_config=reward_config,
        augment_train_pool=augment_train_pool,
        augment_target_minority_frac=augment_target_minority_frac,
        augment_max_rows=augment_max_rows,
    )


def train_one_client_drl_from_local_model_tag(
    local_model: str,
    client_id: str,
    device_data_train: Dict[str, Any],
    device_meta: Dict[str, Dict[str, Any]],
    feature_cols: List[str],
    *,
    client_slot: int,
    n_client_slots: int,
    initial_policy_state_dict: Optional[Dict[str, Any]],
    device: str,
    seed: int,
    total_timesteps: int = 12_000,
    window_size: int = 10,
    max_steps_episode: int = 2000,
    reward_config: Optional[GatewayRewardConfig] = None,
    augment_train_pool: Optional[Dict[str, Any]] = None,
    augment_target_minority_frac: float = 0.0,
    augment_max_rows: int = 5000,
    prox_mu: float = 0.0,
) -> Dict[str, Any]:
    """Convenience wrapper: ``local_model`` in ``{drl_dqn, drl_ppo, drl_a2c}`` → correct SB3 algo."""
    return train_one_client_sb3_fedavg(
        client_id,
        device_data_train,
        device_meta,
        feature_cols,
        algo=sb3_algo_from_local_model(local_model),
        client_slot=client_slot,
        n_client_slots=n_client_slots,
        initial_policy_state_dict=initial_policy_state_dict,
        device=device,
        seed=seed,
        total_timesteps=total_timesteps,
        window_size=window_size,
        max_steps_episode=max_steps_episode,
        reward_config=reward_config,
        augment_train_pool=augment_train_pool,
        augment_target_minority_frac=augment_target_minority_frac,
        augment_max_rows=augment_max_rows,
        prox_mu=prox_mu,
    )
