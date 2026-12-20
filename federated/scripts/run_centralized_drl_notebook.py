"""Reproducible centralised DRL runner for the Phase-1 notebook setup.

The original Phase-1 headline table was exported from ``drl/test_rl_env.ipynb``.
This script turns that notebook path into a command-line experiment while
keeping the existing ``reports/phase1/centralized_drl/drl_test_metrics.json``
untouched.

Examples
--------
Run the thesis-style seed-123 DQN only:

    python federated/scripts/run_centralized_drl_notebook.py --seeds 123 --algos DQN

Run the full 3-seed table:

    python federated/scripts/run_centralized_drl_notebook.py --seeds 42 123 777 --algos DQN PPO A2C

Try the stricter improved variant without replacing the legacy baseline:

    python federated/scripts/run_centralized_drl_notebook.py --variant improved --seeds 123 --algos DQN
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Install gymnasium first: pip install gymnasium") from exc

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated.drl_gateway.env import (  # noqa: E402
    accumulate_guard_step,
    empty_guard_tally,
    guard_tally_report,
    resolve_guard,
)


@dataclass(frozen=True)
class RunVariant:
    scaler_fit: str
    sampling: str
    min_observe: int
    reward_mode: str


VARIANTS = {
    # Closest to drl/test_rl_env.ipynb: scaler fitted before split, attack-prob
    # weighted gateway, no forced observe guard, notebook reward magnitudes.
    "notebook": RunVariant(
        scaler_fit="full",
        sampling="weighted",
        min_observe=0,
        reward_mode="notebook",
    ),
    # Stricter research variant: scaler fitted on train only, uniform device
    # sampling to reduce attack-heavy bias, and a 3-observe guard matching the
    # thesis text. Kept separate so legacy numbers remain auditable.
    "improved": RunVariant(
        scaler_fit="train",
        sampling="uniform",
        min_observe=3,
        reward_mode="notebook",
    ),
}


CATEGORICAL_MAP: dict[str, dict[str, int]] = {
    "proto": {"tcp": 1, "udp": 2, "icmp": 3},
    "ssl_version": {"TLSv10": 1, "TLSv12": 2, "TLSv13": 3},
    "ssl_cipher": {},
    "ssl_resumed": {"F": 0, "T": 1},
    "http_method": {"GET": 1, "POST": 2, "HEAD": 3},
}


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def encode_features(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    df = df_raw.copy()
    drop_cols = ["type"]
    const_cols = [
        c
        for c in df.columns
        if c not in ("src_ip", "label", "type") and df[c].nunique(dropna=True) <= 1
    ]
    drop_cols.extend(const_cols)
    df = df.drop(columns=drop_cols, errors="ignore")

    categorical_maps_used: dict[str, dict[str, int]] = {}
    for col, mapping in CATEGORICAL_MAP.items():
        if col not in df.columns:
            continue
        if mapping:
            df[col] = df[col].map(mapping).fillna(0).astype(np.float32)
            categorical_maps_used[col] = dict(mapping)
        else:
            uniques = df[col].dropna().unique()
            auto_map = {str(v): i + 1 for i, v in enumerate(sorted(uniques))}
            df[col] = df[col].map(lambda v: auto_map.get(str(v), 0)).astype(np.float32)
            categorical_maps_used[col] = auto_map

    feature_cols = [c for c in df.columns if c not in ("src_ip", "label")]
    for col in feature_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(0)
        df[col] = df[col].astype(np.float32)

    meta = {
        "dropped_columns": drop_cols,
        "constant_columns": const_cols,
        "categorical_maps": categorical_maps_used,
    }
    return df, feature_cols, meta


def sample_devices_stratified_by_volume(
    pool: pd.DataFrame,
    n_target: int,
    random_state: int,
) -> list[str]:
    n_target = min(int(n_target), len(pool))
    if n_target <= 0:
        return []
    if n_target >= len(pool):
        return list(pool.index)

    uniq = pool["n_flows"].nunique()
    if uniq < 2:
        return list(pool.sample(n=n_target, random_state=random_state).index)

    q = min(n_target, uniq)
    try:
        strata = pd.qcut(pool["n_flows"], q=q, duplicates="drop")
    except ValueError:
        return list(pool.sample(n=n_target, random_state=random_state).index)

    chosen: list[str] = []
    chosen_set: set[str] = set()
    rs = int(random_state)
    for si, (_, grp) in enumerate(pool.groupby(strata, observed=True)):
        if len(grp) == 0:
            continue
        ip = str(grp.sample(1, random_state=rs + 17 * si).index[0])
        chosen.append(ip)
        chosen_set.add(ip)

    remaining = [str(ip) for ip in pool.index if str(ip) not in chosen_set]
    need = n_target - len(chosen)
    if need > 0 and remaining:
        extra = (
            pool.loc[remaining]
            .sample(n=min(need, len(remaining)), random_state=rs + 999)
            .index.astype(str)
            .tolist()
        )
        chosen.extend(extra)
    return chosen[:n_target]


def select_devices(
    df: pd.DataFrame,
    *,
    min_flows: int,
    n_per_profile: int,
    max_devices_total: int,
    seed: int,
) -> tuple[list[str], pd.DataFrame]:
    device_stats = (
        df.groupby("src_ip")
        .agg(n_flows=("label", "size"), mal_ratio=("label", "mean"))
        .query(f"n_flows >= {int(min_flows)}")
        .sort_values("n_flows", ascending=False)
    )
    device_stats["profile"] = pd.cut(
        device_stats["mal_ratio"],
        bins=[-0.01, 0.20, 0.80, 1.01],
        labels=["benign", "mixed", "attacker"],
    )

    selected_order: list[str] = []
    for po, profile in enumerate(["attacker", "mixed", "benign"]):
        pool = device_stats[device_stats["profile"] == profile]
        selected_order.extend(
            sample_devices_stratified_by_volume(pool, n_per_profile, seed + 10_000 * po)
        )

    seen: set[str] = set()
    selected_ips: list[str] = []
    for ip in selected_order:
        if ip not in seen:
            seen.add(ip)
            selected_ips.append(ip)

    if len(selected_ips) > max_devices_total:
        capped: list[str] = []
        for want in ["mixed", "attacker", "benign"]:
            for ip in selected_ips:
                if str(device_stats.loc[ip, "profile"]) == want and ip not in capped:
                    capped.append(ip)
                if len(capped) >= max_devices_total:
                    break
            if len(capped) >= max_devices_total:
                break
        if len(capped) < max_devices_total:
            for ip in selected_ips:
                if ip not in capped:
                    capped.append(ip)
                if len(capped) >= max_devices_total:
                    break
        selected_ips = capped

    return selected_ips, device_stats


def build_device_tables(
    df: pd.DataFrame,
    selected_ips: list[str],
    device_stats: pd.DataFrame,
) -> tuple[dict[str, pd.DataFrame], dict[str, dict[str, Any]]]:
    device_data_full: dict[str, pd.DataFrame] = {}
    device_meta: dict[str, dict[str, Any]] = {}
    for ip in selected_ips:
        subset = df[df["src_ip"] == ip].drop(columns=["src_ip"]).reset_index(drop=True)
        mal_ratio = float(subset["label"].mean())
        pos = int(subset["label"].sum())
        neg = int(len(subset) - pos)
        device_data_full[ip] = subset
        device_meta[ip] = {
            "name": f"Device_{ip.replace('.', '_')}",
            "profile": str(device_stats.loc[ip, "profile"]),
            "attack_prob": round(max(mal_ratio, 0.05), 3),
            "pos_count": pos,
            "neg_count": neg,
            "n_flows": int(len(subset)),
            "mal_ratio": mal_ratio,
        }
    return device_data_full, device_meta


def temporal_split(
    device_data_full: dict[str, pd.DataFrame],
    *,
    train_frac: float,
    val_frac: float,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    train: dict[str, pd.DataFrame] = {}
    val: dict[str, pd.DataFrame] = {}
    test: dict[str, pd.DataFrame] = {}
    for ip, data in device_data_full.items():
        n = len(data)
        i1 = int(n * train_frac)
        i2 = int(n * (train_frac + val_frac))
        train[ip] = data.iloc[:i1].reset_index(drop=True)
        val[ip] = data.iloc[i1:i2].reset_index(drop=True)
        test[ip] = data.iloc[i2:].reset_index(drop=True)
    return train, val, test


def scale_device_splits(
    train: dict[str, pd.DataFrame],
    val: dict[str, pd.DataFrame],
    test: dict[str, pd.DataFrame],
    feature_cols: list[str],
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame], dict[str, pd.DataFrame], StandardScaler]:
    scaler = StandardScaler()
    train_all = pd.concat(train.values(), ignore_index=True)
    scaler.fit(train_all[feature_cols])

    def _scale(parts: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        out = {}
        for ip, frame in parts.items():
            scaled = frame.copy()
            scaled[feature_cols] = scaler.transform(frame[feature_cols]).astype(np.float32)
            out[ip] = scaled
        return out

    return _scale(train), _scale(val), _scale(test), scaler


class NotebookDevice:
    def __init__(self, device_id: str, data: pd.DataFrame, name: str, attack_prob: float):
        self.device_id = device_id
        self.data = data
        self.name = name
        self.attack_prob = float(attack_prob)
        self.pointer = 0

    def generate_flow(self):
        if self.pointer >= len(self.data):
            self.pointer = 0
        flow = self.data.iloc[self.pointer]
        self.pointer += 1
        return flow

    def reset_pointer(self) -> None:
        self.pointer = 0


class NotebookGateway:
    def __init__(self, devices: list[NotebookDevice], sampling: str):
        self.devices = devices
        self.sampling = sampling
        self._weights = [d.attack_prob for d in devices] if sampling == "weighted" else [1.0] * len(devices)

    def select_device(self) -> NotebookDevice:
        return random.choices(self.devices, weights=self._weights, k=1)[0]


def build_gateway(
    data_dict: dict[str, pd.DataFrame],
    selected_ips: list[str],
    device_meta: dict[str, dict[str, Any]],
    sampling: str,
) -> NotebookGateway:
    devices = [
        NotebookDevice(
            ip,
            data_dict[ip],
            str(device_meta[ip]["name"]),
            float(device_meta[ip]["attack_prob"]),
        )
        for ip in selected_ips
        if ip in data_dict
    ]
    if not devices:
        raise ValueError("No devices available for gateway.")
    return NotebookGateway(devices, sampling=sampling)


class NotebookIoTEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        gateway: NotebookGateway,
        *,
        window_size: int,
        max_steps: int,
        min_observe: int,
        window_label_mode: str,
        reward_mode: str,
    ):
        super().__init__()
        self.gateway = gateway
        self.window_size = int(window_size)
        self.max_steps = int(max_steps)
        self.min_observe = int(min_observe)
        self.window_label_mode = window_label_mode
        self.reward_mode = reward_mode

        sample = gateway.devices[0].data.iloc[0]
        self.feature_cols = [c for c in sample.index if c != "label"]
        self.n_features = len(self.feature_cols)

        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.window_size * self.n_features,),
            dtype=np.float32,
        )

        self._total_steps = 0
        self._buffer: list[np.ndarray] = []
        self._labels: list[int] = []
        self._seg_steps = 0
        self._device: NotebookDevice | None = None

    def _new_segment(self) -> None:
        self._device = self.gateway.select_device()
        self._buffer = []
        self._labels = []
        self._seg_steps = 0
        self._add_flow()

    def _add_flow(self) -> None:
        if self._device is None:
            raise RuntimeError("No active device.")
        flow = self._device.generate_flow()
        feats = flow[self.feature_cols].values.astype(np.float32)
        label = int(flow["label"])
        if len(self._buffer) >= self.window_size:
            self._buffer.pop(0)
            self._labels.pop(0)
        self._buffer.append(feats)
        self._labels.append(label)
        self._seg_steps += 1

    def _get_obs(self) -> np.ndarray:
        obs = np.zeros(self.window_size * self.n_features, dtype=np.float32)
        for i, feats in enumerate(self._buffer):
            start = i * self.n_features
            obs[start : start + self.n_features] = feats
        return obs

    @property
    def _window_label(self) -> int:
        if self.window_label_mode == "majority":
            return 1 if sum(self._labels) > len(self._labels) / 2 else 0
        return 1 if any(label == 1 for label in self._labels) else 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._total_steps = 0
        for dev in self.gateway.devices:
            dev.reset_pointer()
        self._new_segment()
        return self._get_obs(), {}

    def step(self, action):
        attempted = int(action)
        self._total_steps += 1
        wl = self._window_label
        executed, kind = resolve_guard(attempted, self._seg_steps, self.min_observe)

        info = {
            "device": self._device.name if self._device is not None else "",
            "seg_steps": self._seg_steps,
            "window_label": wl,
            "attempted_action": attempted,
            "executed_action": executed,
            "action": executed,
            "guard_step": kind,
            "guard_open": kind in ("observe_after_guard_open", "accepted_decision"),
            "guard_blocked": kind == "blocked_terminal",
        }

        if executed == 2:
            reward = -0.1 if self._seg_steps < self.window_size else -1.0
            if kind == "blocked_terminal":
                info["blocked_terminal_reward"] = float(reward)
            self._add_flow()
        else:
            early_ratio = max(0, self.window_size - self._seg_steps) / self.window_size
            early_bonus = 5.0 * early_ratio
            if self.reward_mode == "compact":
                if executed == wl:
                    reward = 1.0
                else:
                    reward = -2.0
            elif executed == 1 and wl == 1:
                reward = 10.0 + early_bonus
            elif executed == 0 and wl == 0:
                reward = 10.0
            else:
                reward = -20.0
            info["early_bonus"] = early_bonus if (executed == 1 and wl == 1) else 0.0
            self._new_segment()

        terminated = self._total_steps >= self.max_steps
        return self._get_obs(), reward, terminated, False, info


def make_model(algo: str, env: gym.Env, seed: int, device: str, policy_kwargs: dict[str, Any]):
    from stable_baselines3 import A2C, DQN, PPO

    algo = algo.upper()
    if algo == "DQN":
        return DQN(
            "MlpPolicy",
            env,
            policy_kwargs=policy_kwargs,
            verbose=1,
            learning_rate=5e-4,
            buffer_size=100_000,
            learning_starts=10_000,
            batch_size=128,
            gamma=0.99,
            exploration_fraction=0.3,
            exploration_final_eps=0.05,
            target_update_interval=1000,
            seed=seed,
            device=device,
        )
    if algo == "PPO":
        return PPO(
            "MlpPolicy",
            env,
            policy_kwargs=policy_kwargs,
            verbose=1,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=128,
            n_epochs=10,
            gamma=0.99,
            clip_range=0.2,
            ent_coef=0.01,
            seed=seed,
            device=device,
        )
    if algo == "A2C":
        return A2C(
            "MlpPolicy",
            env,
            policy_kwargs=policy_kwargs,
            verbose=1,
            learning_rate=7e-4,
            n_steps=16,
            gamma=0.99,
            ent_coef=0.01,
            seed=seed,
            device=device,
        )
    raise ValueError(f"Unknown algorithm {algo!r}; expected DQN, PPO, or A2C.")


def evaluate_drl(
    model,
    gateway: NotebookGateway,
    *,
    window_size: int,
    n_steps: int,
    seed: int,
    min_observe: int,
    window_label_mode: str,
    reward_mode: str,
) -> dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    env = NotebookIoTEnv(
        gateway,
        window_size=window_size,
        max_steps=n_steps,
        min_observe=min_observe,
        window_label_mode=window_label_mode,
        reward_mode=reward_mode,
    )
    obs, _ = env.reset(seed=seed)
    y_true: list[int] = []
    y_pred: list[int] = []
    action_distribution: Counter[int] = Counter()
    attempted_distribution: Counter[int] = Counter()
    guard_tally = empty_guard_tally()

    for _ in range(n_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, _, info = env.step(action)
        executed = int(info["executed_action"])
        action_distribution[executed] += 1
        attempted_distribution[int(info["attempted_action"])] += 1
        accumulate_guard_step(guard_tally, info)
        if info.get("guard_step") == "accepted_decision":
            y_true.append(int(info["window_label"]))
            y_pred.append(executed)
        if terminated:
            obs, _ = env.reset(seed=seed)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)) if y_true else 0.0,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)) if y_true else 0.0,
        "recall": float(recall_score(y_true, y_pred, zero_division=0)) if y_true else 0.0,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)) if y_true else 0.0,
        "fpr": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "n_classifications": int(len(y_true)),
        "action_distribution": {str(k): int(v) for k, v in sorted(action_distribution.items())},
        "attempted_action_distribution": {
            str(k): int(v) for k, v in sorted(attempted_distribution.items())
        },
        "guard_counts": guard_tally_report(guard_tally),
        "n_eval_steps": int(n_steps),
        "window_size": int(window_size),
    }


def prepare_data(args, variant: RunVariant):
    data_path = PROJECT_ROOT / args.data
    df_raw = pd.read_csv(data_path, low_memory=False)
    df, feature_cols, feature_meta = encode_features(df_raw)

    selected_ips, device_stats = select_devices(
        df,
        min_flows=args.min_flows,
        n_per_profile=args.n_per_profile,
        max_devices_total=args.max_devices_total,
        seed=args.selection_seed,
    )

    if variant.scaler_fit == "full":
        scaler = StandardScaler()
        df[feature_cols] = scaler.fit_transform(df[feature_cols]).astype(np.float32)
        device_data_full, device_meta = build_device_tables(df, selected_ips, device_stats)
        train, val, test = temporal_split(
            device_data_full,
            train_frac=args.train_frac,
            val_frac=args.val_frac,
        )
    elif variant.scaler_fit == "train":
        device_data_full, device_meta = build_device_tables(df, selected_ips, device_stats)
        train, val, test = temporal_split(
            device_data_full,
            train_frac=args.train_frac,
            val_frac=args.val_frac,
        )
        train, val, test, scaler = scale_device_splits(train, val, test, feature_cols)
    else:
        raise ValueError(f"Unknown scaler_fit={variant.scaler_fit!r}.")

    manifest = {
        "selection_seed": int(args.selection_seed),
        "min_flows": int(args.min_flows),
        "n_per_profile_cap": int(args.n_per_profile),
        "max_devices_total": int(args.max_devices_total),
        "profile_counts": dict(Counter(str(device_stats.loc[ip, "profile"]) for ip in selected_ips)),
        "clients": [
            {
                "client_id": ip,
                **device_meta[ip],
            }
            for ip in selected_ips
        ],
    }
    return train, val, test, device_meta, selected_ips, feature_cols, feature_meta, manifest


def parse_algos(values: list[str]) -> list[str]:
    algos: list[str] = []
    for value in values:
        algos.extend(x.strip().upper() for x in value.split(",") if x.strip())
    bad = [a for a in algos if a not in {"DQN", "PPO", "A2C"}]
    if bad:
        raise SystemExit(f"Unknown algorithms: {bad}. Choose from DQN, PPO, A2C.")
    return algos or ["DQN", "PPO", "A2C"]


def timestep_for_algo(args, algo: str) -> int:
    if args.timesteps is not None:
        return int(args.timesteps)
    if algo == "DQN":
        return int(args.dqn_timesteps)
    if algo == "PPO":
        return int(args.ppo_timesteps)
    if algo == "A2C":
        return int(args.a2c_timesteps)
    raise ValueError(algo)


def write_multiseed_markdown(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        f"# Centralised DRL multi-seed summary ({payload['variant']})",
        "",
        f"- Run id: `{payload['run_id']}`",
        f"- Tag: `{payload['tag']}`",
        f"- Selection seed: `{payload['selection_seed']}`",
        "",
        f"- Budget unit: `{payload.get('budget_unit', 'environment_steps')}`",
        f"- Shared step count: `{payload.get('shared_timesteps')}`",
        "",
        "| Algo | Steps | Accuracy mean [95% CI] | F1 mean [95% CI] | F1 values | Seeds |",
        "|---|---:|---|---|---|---|",
    ]
    for algo, row in payload["aggregate"].items():
        seeds = ", ".join(str(s) for s in row["seeds"])
        f1 = row["f1"]
        acc = row["accuracy"]
        lines.append(
            "| {algo} | {steps} | {acc:.3f} [{lo_a}, {hi_a}] | {f1:.3f} [{lo_f}, {hi_f}] | {vals} | {seeds} |".format(
                algo=algo,
                steps=row.get("timesteps", ""),
                acc=acc["mean"],
                lo_a=None if acc["ci95_low"] is None else round(acc["ci95_low"], 3),
                hi_a=None if acc["ci95_high"] is None else round(acc["ci95_high"], 3),
                f1=f1["mean"],
                lo_f=None if f1["ci95_low"] is None else round(f1["ci95_low"], 3),
                hi_f=None if f1["ci95_high"] is None else round(f1["ci95_high"], 3),
                vals=", ".join(f"{v:.3f}" for v in f1["values"]),
                seeds=seeds,
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="pfe-dataset-main/iot_dataset_clean.csv")
    p.add_argument("--variant", choices=sorted(VARIANTS), default="notebook")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument(
        "--revision-protocol",
        action="store_true",
        help=(
            "Train DQN, PPO, and A2C for the same step count "
            "(1,000,000 environment steps) on seeds 0,1,2,3,42. "
            "Does not overwrite drl_test_metrics.json."
        ),
    )
    p.add_argument(
        "--selection-seed",
        type=int,
        default=42,
        help="Device-cohort selection seed. Keep fixed across training seeds for multi-seed statistics.",
    )
    p.add_argument("--algos", nargs="+", default=["DQN", "PPO", "A2C"])
    p.add_argument("--timesteps", type=int, default=None, help="Override all per-algo timestep defaults.")
    p.add_argument("--dqn-timesteps", type=int, default=1_000_000)
    p.add_argument("--ppo-timesteps", type=int, default=750_000)
    p.add_argument("--a2c-timesteps", type=int, default=750_000)
    p.add_argument("--eval-steps", type=int, default=10_000)
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--max-steps-episode", type=int, default=2000)
    p.add_argument("--min-flows", type=int, default=300)
    p.add_argument("--n-per-profile", type=int, default=5)
    p.add_argument("--max-devices-total", type=int, default=18)
    p.add_argument("--train-frac", type=float, default=0.70)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--device", default="auto")
    p.add_argument("--tag", default="thesis")
    p.add_argument("--out-dir", default="reports/phase1/centralized_drl")
    p.add_argument("--model-dir", default="model/drl/centralized_notebook")
    p.add_argument("--no-save-models", action="store_true")
    p.add_argument("--progress", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    from federated.revision_protocol import apply_central_revision, mean_ci95

    apply_central_revision(args)
    variant = VARIANTS[args.variant]
    algos = parse_algos(args.algos)

    out_dir = PROJECT_ROOT / args.out_dir
    model_dir = PROJECT_ROOT / args.model_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.no_save_models:
        model_dir.mkdir(parents=True, exist_ok=True)

    train, _val, test, device_meta, selected_ips, feature_cols, feature_meta, manifest = prepare_data(args, variant)
    train_gateway = build_gateway(train, selected_ips, device_meta, variant.sampling)
    test_gateway = build_gateway(test, selected_ips, device_meta, variant.sampling)

    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    all_seed_results: dict[str, dict[str, Any]] = {}

    print(
        json.dumps(
            {
                "variant": args.variant,
                "run_id": run_id,
                "algos": algos,
                "seeds": args.seeds,
                "selection_seed": args.selection_seed,
                "n_clients": len(selected_ips),
                "n_features": len(feature_cols),
                "profile_counts": manifest["profile_counts"],
                "scaler_fit": variant.scaler_fit,
                "sampling": variant.sampling,
                "min_observe": variant.min_observe,
            },
            indent=2,
        ),
        flush=True,
    )

    for seed in args.seeds:
        seed_results: dict[str, Any] = {}
        for algo in algos:
            set_global_seeds(int(seed))
            timesteps = timestep_for_algo(args, algo)
            print(f"\n[centralized-drl] seed={seed} algo={algo} timesteps={timesteps}", flush=True)
            env = NotebookIoTEnv(
                train_gateway,
                window_size=args.window,
                max_steps=args.max_steps_episode,
                min_observe=variant.min_observe,
                window_label_mode="majority",
                reward_mode=variant.reward_mode,
            )
            model = make_model(
                algo,
                env,
                seed=int(seed),
                device=args.device,
                policy_kwargs={"net_arch": [256, 256]},
            )
            model.learn(total_timesteps=timesteps, progress_bar=bool(args.progress), log_interval=50)
            metrics = evaluate_drl(
                model,
                test_gateway,
                window_size=args.window,
                n_steps=args.eval_steps,
                seed=int(seed) + 999,
                min_observe=variant.min_observe,
                window_label_mode="majority",
                reward_mode=variant.reward_mode,
            )
            metrics["timesteps_trained"] = int(timesteps)
            metrics["seed"] = int(seed)
            metrics["algo"] = algo
            seed_results[algo] = metrics
            print(
                f"[centralized-drl] {algo} seed={seed} "
                f"acc={metrics['accuracy']:.4f} precision={metrics['precision']:.4f} "
                f"recall={metrics['recall']:.4f} f1={metrics['f1']:.4f} fpr={metrics['fpr']:.4f}",
                flush=True,
            )

            if not args.no_save_models:
                model_path = model_dir / f"{args.variant}_{args.tag}_{run_id}_seed{seed}_{algo.lower()}.zip"
                model.save(model_path)
                metrics["model_path"] = str(model_path)

        payload = {
            "kind": "centralized_drl_notebook_runner",
            "variant": args.variant,
            "run_id": run_id,
            "tag": args.tag,
            "seed": int(seed),
            "selection_seed": int(args.selection_seed),
            "algos": algos,
            "feature_cols": feature_cols,
            "feature_meta": feature_meta,
            "config": {
                "scaler_fit": variant.scaler_fit,
                "sampling": variant.sampling,
                "min_observe": variant.min_observe,
                "reward_mode": variant.reward_mode,
                "window_size": int(args.window),
                "eval_steps": int(args.eval_steps),
                "train_frac": float(args.train_frac),
                "val_frac": float(args.val_frac),
            },
            "manifest": manifest,
            "metrics": seed_results,
        }
        seed_path = out_dir / f"drl_test_metrics_{args.variant}_{args.tag}_{run_id}_seed{seed}.json"
        if seed_path.name == "drl_test_metrics.json":
            raise SystemExit("Refusing to overwrite reports/phase1/centralized_drl/drl_test_metrics.json")
        with open(seed_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, default=str)
        print(f"[centralized-drl] wrote {seed_path.relative_to(PROJECT_ROOT)}", flush=True)
        all_seed_results[str(seed)] = seed_results

    if len(args.seeds) > 1:
        aggregate: dict[str, dict[str, Any]] = {}
        for algo in algos:
            aggregate[algo] = {}
            for metric in ("accuracy", "precision", "recall", "f1", "fpr"):
                vals = [float(all_seed_results[str(seed)][algo][metric]) for seed in args.seeds]
                aggregate[algo][metric] = mean_ci95(vals)
            aggregate[algo]["seeds"] = [int(s) for s in args.seeds]
            aggregate[algo]["timesteps"] = int(
                args.timesteps
                if args.timesteps is not None
                else {"DQN": args.dqn_timesteps, "PPO": args.ppo_timesteps, "A2C": args.a2c_timesteps}[algo]
            )
        agg_payload = {
            "kind": "centralized_drl_notebook_runner_multiseed",
            "budget_unit": "environment_steps",
            "shared_timesteps": bool(
                len({aggregate[a]["timesteps"] for a in algos}) == 1
            ),
            "variant": args.variant,
            "run_id": run_id,
            "tag": args.tag,
            "selection_seed": int(args.selection_seed),
            "aggregate": aggregate,
            "seed_results": all_seed_results,
        }
        agg_path = out_dir / f"drl_test_metrics_{args.variant}_{args.tag}_{run_id}_multiseed.json"
        with open(agg_path, "w", encoding="utf-8") as f:
            json.dump(agg_payload, f, indent=2, default=str)
        print(f"[centralized-drl] wrote {agg_path.relative_to(PROJECT_ROOT)}", flush=True)
        md_path = out_dir / f"drl_test_metrics_{args.variant}_{args.tag}_{run_id}_multiseed.md"
        write_multiseed_markdown(md_path, agg_payload)
        print(f"[centralized-drl] wrote {md_path.relative_to(PROJECT_ROOT)}", flush=True)


if __name__ == "__main__":
    main()
