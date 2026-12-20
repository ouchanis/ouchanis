"""Gateway simulation + Gymnasium env (same semantics as `test_rl_env.ipynb` Section 5–6)."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, List, Tuple

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "federated.drl_gateway requires gymnasium. Install: pip install gymnasium"
    ) from e


class IoTDevice:
    """Virtual IoT device streaming sequential network flows."""

    def __init__(self, device_id: str, data: "pd.DataFrame", name: str = "Unknown", attack_prob: float = 0.1):
        self.device_id = device_id
        self.data = data
        self.name = name
        self.attack_prob = attack_prob
        self.pointer = 0
        self.exhausted = False

    def generate_flow(self):
        if self.pointer >= len(self.data):
            self.exhausted = True
            self.pointer = 0
        flow = self.data.iloc[self.pointer]
        self.pointer += 1
        return flow

    def reset_pointer(self):
        self.pointer = 0
        self.exhausted = False

    @property
    def remaining(self):
        return max(0, len(self.data) - self.pointer)

    def __repr__(self):
        return f"IoTDevice({self.name}, {len(self.data)} flows, atk={self.attack_prob:.1%})"


class Gateway:
    """Edge gateway — uniform or weighted device selection."""

    def __init__(self, devices: List[IoTDevice], weighted: bool = False):
        self.devices = devices
        self.weighted = weighted
        if weighted:
            self._weights = [d.attack_prob for d in devices]
        else:
            self._weights = [1.0] * len(devices)

    def select_device(self):
        return random.choices(self.devices, weights=self._weights, k=1)[0]

    def collect_traffic(self):
        device = self.select_device()
        return device.device_id, device.generate_flow()


def build_gateway_pool(
    data_dict: dict[str, "pd.DataFrame"],
    client_order: List[str],
    device_meta: dict[str, dict[str, Any]],
    weighted: bool = False,
) -> Tuple[List[IoTDevice], Gateway]:
    devices = [
        IoTDevice(
            ip,
            data_dict[ip],
            device_meta[ip]["name"],
            float(device_meta[ip]["attack_prob"]),
        )
        for ip in client_order
        if ip in data_dict
    ]
    if not devices:
        raise ValueError("No devices in pool; check client_order and data_dict keys.")
    return devices, Gateway(devices, weighted=weighted)


@dataclass(frozen=True)
class GatewayRewardConfig:
    """Multi-objective shaping for sequential IDS (see thesis / literature review).

    Penalties are **positive magnitudes** subtracted from the reward on errors.
    ``observe_cost`` is a **positive** cost per Observe step (reward is ``-observe_cost``).

    Symmetric errors match the legacy single ``R_WRONG`` when FP and FN penalties are equal.
    """

    correct_reward: float = 1.0
    false_positive_penalty: float = 2.0
    false_negative_penalty: float = 2.0
    observe_cost: float = 0.1


def resolve_guard(attempted: int, seg_steps: int, min_observe: int) -> tuple[int, str]:
    """Separate the action the policy requested from the action the guard executes.

    A terminal action before ``min_observe`` flows is rewritten to Observe.
    The returned kind is one of ``blocked_terminal``,
    ``observe_while_guard_closed``, ``observe_after_guard_open``, or
    ``accepted_decision``. Confusion counts use only ``accepted_decision``.
    """
    attempted = int(attempted)
    guard_open = int(seg_steps) >= int(min_observe)
    if attempted in (0, 1) and not guard_open:
        return 2, "blocked_terminal"
    if attempted == 2 and not guard_open:
        return 2, "observe_while_guard_closed"
    if attempted == 2:
        return 2, "observe_after_guard_open"
    return attempted, "accepted_decision"


def empty_guard_tally() -> dict[str, float]:
    """Zero counts for one rollout."""
    return {
        "guard_blocked_terminals": 0,
        "observe_after_guard_open": 0,
        "accepted_decisions": 0,
        "observe_while_guard_closed": 0,
        "blocked_terminal_reward_sum": 0.0,
    }


def accumulate_guard_step(tally: dict[str, float], info: dict) -> None:
    """Add one env step to a guard tally. Steps with no ``guard_step`` are ignored."""
    kind = info.get("guard_step")
    if kind == "blocked_terminal":
        tally["guard_blocked_terminals"] += 1
        tally["blocked_terminal_reward_sum"] += float(info.get("blocked_terminal_reward", 0.0))
    elif kind == "observe_after_guard_open":
        tally["observe_after_guard_open"] += 1
    elif kind == "observe_while_guard_closed":
        tally["observe_while_guard_closed"] += 1
    elif kind == "accepted_decision":
        tally["accepted_decisions"] += 1


def guard_tally_report(tally: dict[str, float]) -> dict[str, float | int]:
    """Integer counts plus the share of executed Observe steps that were learned.

    Learned means the policy selected Observe after the guard was already open.
    Blocked terminals and pre-guard Observe are the other two executed Observe sources.
    """
    blocked = int(tally["guard_blocked_terminals"])
    learned = int(tally["observe_after_guard_open"])
    accepted = int(tally["accepted_decisions"])
    early = int(tally["observe_while_guard_closed"])
    executed_observe = blocked + learned + early
    return {
        "guard_blocked_terminals": blocked,
        "observe_after_guard_open": learned,
        "accepted_decisions": accepted,
        "observe_while_guard_closed": early,
        "blocked_terminal_reward_sum": float(tally["blocked_terminal_reward_sum"]),
        "executed_observe_steps": executed_observe,
        "learned_observe_share_of_executed_observe": (
            float(learned) / float(executed_observe) if executed_observe else 0.0
        ),
    }


class IoTEnv(gym.Env):
    """Temporal IoT malware-detection RL environment (sliding window + device one-hot)."""

    metadata = {"render_modes": []}

    # Legacy defaults (instance uses :class:`GatewayRewardConfig` when none passed).
    R_CORRECT = 1.0
    R_WRONG = -2.0
    R_CONT = -0.1

    def __init__(
        self,
        gateway: Gateway,
        window_size: int = 10,
        max_steps: int = 2000,
        min_observe: int = 3,
        window_label_mode: str = "majority",
        feature_cols: list[str] | None = None,
        reward_config: GatewayRewardConfig | None = None,
        federated_device_oh_pad: int | None = None,
        federated_client_slot: int | None = None,
    ):
        super().__init__()
        self.gateway = gateway
        self.window_size = int(window_size)
        self.max_steps = int(max_steps)
        self.min_observe = int(min_observe)
        self.window_label_mode = window_label_mode
        self.n_devices = len(gateway.devices)
        # Defaults match legacy class constants: +1 correct, -2 wrong (symmetric), -0.1 observe.
        self._reward_cfg = reward_config or GatewayRewardConfig()

        if feature_cols is not None:
            self.feature_cols = list(feature_cols)
        else:
            sample = gateway.devices[0].data.iloc[0]
            self.feature_cols = [c for c in sample.index if c != "label"]
        self.n_features = len(self.feature_cols)

        if federated_device_oh_pad is not None:
            pad = int(federated_device_oh_pad)
            if pad < 1:
                raise ValueError("federated_device_oh_pad must be >= 1.")
            slot = 0 if federated_client_slot is None else int(federated_client_slot)
            if slot < 0 or slot >= pad:
                raise ValueError("federated_client_slot must be in [0, federated_device_oh_pad).")
            self._fed_pad = pad
            self._fed_slot = slot
        else:
            self._fed_pad = None
            self._fed_slot = None

        oh_len = self._fed_pad if self._fed_pad is not None else self.n_devices
        obs_dim = self.window_size * self.n_features + oh_len + 1
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_dim,),
            dtype=np.float32,
        )

        self._total_steps = 0
        self._buffer: list = []
        self._labels: list = []
        self._seg_steps = 0
        self._observe_actions_this_segment = 0
        self._blocked_this_segment = 0
        self._learned_observe_this_segment = 0
        self._device: IoTDevice | None = None
        self._device_idx = 0

        self._ep_rewards: list[float] = []
        self._ep_actions: dict[int, int] = defaultdict(int)
        self._ep_attempted: dict[int, int] = defaultdict(int)
        self._ep_guard = empty_guard_tally()

    @property
    def reward_config(self) -> GatewayRewardConfig:
        return self._reward_cfg

    def _new_segment(self):
        self._device_idx = self.gateway.devices.index(self.gateway.select_device())
        self._device = self.gateway.devices[self._device_idx]
        self._buffer = []
        self._labels = []
        self._seg_steps = 0
        self._observe_actions_this_segment = 0
        self._blocked_this_segment = 0
        self._learned_observe_this_segment = 0
        self._add_flow()

    def _add_flow(self):
        assert self._device is not None
        flow = self._device.generate_flow()
        feats = flow[self.feature_cols].values.astype(np.float32)
        label = int(flow["label"])
        if len(self._buffer) >= self.window_size:
            self._buffer.pop(0)
            self._labels.pop(0)
        self._buffer.append(feats)
        self._labels.append(label)
        self._seg_steps += 1

    def _get_obs(self):
        window = np.zeros(self.window_size * self.n_features, dtype=np.float32)
        for i, feats in enumerate(self._buffer):
            s = i * self.n_features
            window[s : s + self.n_features] = feats

        dev_oh = np.zeros(
            self._fed_pad if self._fed_pad is not None else self.n_devices,
            dtype=np.float32,
        )
        if self._fed_pad is not None:
            dev_oh[self._fed_slot] = 1.0
        else:
            dev_oh[self._device_idx] = 1.0

        fill_ratio = np.array([len(self._buffer) / self.window_size], dtype=np.float32)
        return np.concatenate([window, dev_oh, fill_ratio])

    @property
    def _window_label(self):
        if self.window_label_mode == "majority":
            return 1 if sum(self._labels) > len(self._labels) / 2 else 0
        return 1 if any(l == 1 for l in self._labels) else 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._total_steps = 0
        self._ep_rewards = []
        self._ep_actions = defaultdict(int)
        self._ep_attempted = defaultdict(int)
        self._ep_guard = empty_guard_tally()
        for dev in self.gateway.devices:
            dev.reset_pointer()
        self._new_segment()
        return self._get_obs(), {}

    def step(self, action):
        attempted = int(action)
        self._total_steps += 1
        wl = self._window_label
        executed, kind = resolve_guard(attempted, self._seg_steps, self.min_observe)
        self._ep_attempted[attempted] += 1
        self._ep_actions[executed] += 1

        info = {
            "device": self._device.name,
            "seg_steps": self._seg_steps,
            "window_label": wl,
            "attempted_action": attempted,
            "executed_action": executed,
            "action": executed,
            "guard_step": kind,
            "guard_open": kind in ("observe_after_guard_open", "accepted_decision"),
            "guard_blocked": kind == "blocked_terminal",
        }

        rc = self._reward_cfg
        if executed == 2:
            # A blocked terminal is paid the observe cost. That is r_varnothing = -c_o.
            reward = -rc.observe_cost
            self._observe_actions_this_segment += 1
            if kind == "blocked_terminal":
                self._blocked_this_segment += 1
                info["blocked_terminal_reward"] = float(reward)
            elif kind == "observe_after_guard_open":
                self._learned_observe_this_segment += 1
            self._add_flow()
        else:
            if executed == 1 and wl == 0:
                reward = -rc.false_positive_penalty
                tag = "FP"
            elif executed == 0 and wl == 1:
                reward = -rc.false_negative_penalty
                tag = "FN"
            else:
                reward = rc.correct_reward
                tag = "TP" if (executed == 1 and wl == 1) else "TN"

            info["classification"] = tag
            info["n_observe_before_decision"] = int(self._observe_actions_this_segment)
            info["n_guard_blocked_before_decision"] = int(self._blocked_this_segment)
            info["n_learned_observe_before_decision"] = int(self._learned_observe_this_segment)
            info["fill_ratio"] = len(self._buffer) / self.window_size
            self._new_segment()

        accumulate_guard_step(self._ep_guard, info)
        self._ep_rewards.append(reward)
        terminated = self._total_steps >= self.max_steps
        if terminated:
            info["episode_reward"] = sum(self._ep_rewards)
            info["action_dist"] = dict(self._ep_actions)
            info["attempted_action_dist"] = dict(self._ep_attempted)
            info["guard_counts"] = guard_tally_report(self._ep_guard)

        return self._get_obs(), reward, terminated, False, info
