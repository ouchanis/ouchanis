"""State dependence of a local greedy policy, measured before aggregation.

Proposition 1 shows that a single-class client has a constant-action
optimum. It does not show that neural training reaches that optimum.
The diagnostic here is the observation that would support that second
claim: on one fixed probe, the fraction of states whose greedy action
differs from the client's most common greedy action. Zero means the
greedy action ignores the probe. The probe is built from held-out rows
and does not change between rounds.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import pandas as pd

PROBE_WINDOWS = 32


def state_dependence(actions: Sequence[int]) -> Dict[str, Any]:
    """Fraction of actions that differ from the modal action.

    Ties break toward the smaller action id, so the same multiset always
    yields the same mode. An empty probe has no dependence.
    """
    cleaned = [int(a) for a in actions]
    counts = Counter(cleaned)
    n = len(cleaned)
    if n == 0:
        return {
            "n_probe": 0,
            "state_dependence": None,
            "modal_action": None,
            "modal_count": 0,
            "action_counts": {},
        }
    modal_action = min(counts, key=lambda action: (-counts[action], action))
    modal_count = int(counts[modal_action])
    return {
        "n_probe": n,
        "state_dependence": float(n - modal_count) / float(n),
        "modal_action": int(modal_action),
        "modal_count": modal_count,
        "action_counts": {str(k): int(v) for k, v in sorted(counts.items())},
    }


def _pack_window(
    rows: np.ndarray,
    *,
    window_size: int,
    n_features: int,
    client_slot: int,
    n_slots: int,
    n_observed: int,
) -> np.ndarray:
    window = np.zeros(window_size * n_features, dtype=np.float32)
    take = min(int(n_observed), window_size, len(rows))
    for i in range(take):
        start = i * n_features
        window[start : start + n_features] = rows[i]
    one_hot = np.zeros(int(n_slots), dtype=np.float32)
    one_hot[int(client_slot)] = 1.0
    fill = np.array([take / float(window_size)], dtype=np.float32)
    return np.concatenate([window, one_hot, fill])


def build_probe_observations(
    frame: pd.DataFrame,
    feature_cols: Sequence[str],
    *,
    window_size: int,
    client_slot: int,
    n_slots: int,
    n_probe: int = PROBE_WINDOWS,
) -> np.ndarray:
    """Evenly spaced windows from ``frame``, plus one one-flow prefix.

    Spacing is deterministic. The same frame always yields the same probe,
    so a change in state dependence is a change in the policy.
    """
    cols = list(feature_cols)
    window_size = int(window_size)
    n_features = len(cols)
    obs_dim = window_size * n_features + int(n_slots) + 1
    if frame is None or len(frame) == 0 or n_features == 0 or window_size < 1:
        return np.zeros((0, obs_dim), dtype=np.float32)
    feats = frame.loc[:, cols].to_numpy(dtype=np.float32)
    n_rows = int(feats.shape[0])
    max_start = max(0, n_rows - window_size)
    n_keep = max(1, min(int(n_probe), max_start + 1))
    starts: List[int] = []
    for i in range(n_keep):
        start = 0 if n_keep == 1 else int(round(i * max_start / (n_keep - 1)))
        if not starts or starts[-1] != start:
            starts.append(start)
    observations = []
    for start in starts:
        chunk = feats[start : start + window_size]
        observations.append(
            _pack_window(
                chunk,
                window_size=window_size,
                n_features=n_features,
                client_slot=client_slot,
                n_slots=n_slots,
                n_observed=len(chunk),
            )
        )
    if window_size > 1:
        observations.append(
            _pack_window(
                feats[:1],
                window_size=window_size,
                n_features=n_features,
                client_slot=client_slot,
                n_slots=n_slots,
                n_observed=1,
            )
        )
    return np.stack(observations).astype(np.float32)


def greedy_actions(
    policy_state_dict: Mapping[str, Any],
    probe: np.ndarray,
    *,
    algo: str,
    device: str,
    seed: int,
) -> List[int]:
    """Deterministic action of ``policy_state_dict`` on every probe row.

    DQN uses the greedy Q action. PPO and A2C use the deterministic policy
    mode. The probe is not stepped, so the measurement does not move the weights.
    """
    if probe.size == 0:
        return []
    import gymnasium as gym
    from gymnasium import spaces

    from federated.drl_gateway.evaluate import _build_sb3_eval_model

    class _ProbeEnv(gym.Env):
        def __init__(self, obs_dim: int):
            super().__init__()
            self.observation_space = spaces.Box(
                low=-np.inf, high=np.inf, shape=(int(obs_dim),), dtype=np.float32
            )
            self.action_space = spaces.Discrete(3)

        def reset(self, seed=None, options=None):
            super().reset(seed=seed)
            return np.zeros(self.observation_space.shape, dtype=np.float32), {}

        def step(self, action):
            obs, _ = self.reset()
            return obs, 0.0, True, False, {}

    env = _ProbeEnv(probe.shape[1])
    model = _build_sb3_eval_model(
        str(algo).upper(),
        env,
        seed=int(seed),
        device=str(device),
        enable_local_finetune=False,
    )
    model.policy.load_state_dict(dict(policy_state_dict), strict=True)
    predicted, _ = model.predict(probe, deterministic=True)
    return [int(a) for a in np.asarray(predicted).reshape(-1)]


def score_client_policy(
    *,
    client_id: str,
    profile: str,
    policy_state_dict: Mapping[str, Any],
    probe: np.ndarray,
    algo: str,
    device: str,
    seed: int,
) -> Dict[str, Any]:
    """State dependence of one local policy on its fixed probe."""
    actions = greedy_actions(
        policy_state_dict,
        probe,
        algo=algo,
        device=device,
        seed=seed,
    )
    row = state_dependence(actions)
    row["client_id"] = str(client_id)
    row["profile"] = str(profile)
    row["single_class"] = str(profile) != "mixed"
    return row


def dependence_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Mean state dependence for single-class clients and for mixed clients."""

    def _mean(group: Sequence[Mapping[str, Any]]) -> float | None:
        values = [
            float(row["state_dependence"])
            for row in group
            if row.get("state_dependence") is not None
        ]
        if not values:
            return None
        return float(sum(values) / len(values))

    single = [row for row in rows if row.get("single_class")]
    mixed = [row for row in rows if not row.get("single_class")]
    return {
        "n_single_class": len(single),
        "n_mixed": len(mixed),
        "single_class_mean": _mean(single),
        "mixed_mean": _mean(mixed),
    }


def state_dependence_curve(round_logs: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Per-round means. Rounds that did not record the probe are omitted."""
    curve: List[Dict[str, Any]] = []
    for row in round_logs:
        summary = row.get("state_dependence_summary")
        if not summary:
            continue
        curve.append({"round_idx": int(row.get("round_idx", len(curve) + 1)), **dict(summary)})
    return curve
