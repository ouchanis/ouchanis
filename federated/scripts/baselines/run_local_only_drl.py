"""Approach #3 — Local-only DRL baseline.

Defense framing: "what happens if each device learns alone, with no
federation?". Each selected client trains its own Stable-Baselines3 agent
on its own train split (no FedAvg, no shared init, no augmentation). The
report aggregates per-client test metrics so the row is directly comparable
to the FedAvg + DRL and HFL + DRL rows.

This is the *honest* one-class-client failure mode: the policy of a
single-class client is forced to be degenerate (always-malicious or
always-benign) because the client has no minority-class examples to
contradict it.

Run from repo root:

    python federated/scripts/baselines/run_local_only_drl.py --algo DQN
    python federated/scripts/baselines/run_local_only_drl.py \
        --algo DQN --timesteps 50000 --tag thesis
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np

from federated.scripts.baselines._common import (
    PROJECT_ROOT,
    add_cohort_args,
    aggregate_per_client_metrics,
    resolve_cohort,
    stamped_summary_print,
    write_baseline_report,
)
from federated.client.local_drl_fedavg import train_one_client_sb3_fedavg
from federated.drl_gateway.env import (
    GatewayRewardConfig,
    IoTEnv,
    accumulate_guard_step,
    build_gateway_pool,
    empty_guard_tally,
    guard_tally_report,
)
from federated.drl_gateway.evaluate import per_client_metrics_from_counts
from federated.drl_gateway.fl_dqn_defaults import (
    NET_ARCH,
    default_fl_reward_config,
    sb3_algo_from_local_model,
)
from federated.drl_gateway.prep import build_scaled_device_splits


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Local-only DRL baseline (per-client SB3, no FedAvg).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_cohort_args(p)
    p.add_argument("--algo", default="DQN", choices=["DQN", "PPO", "A2C"])
    p.add_argument("--timesteps", type=int, default=20_000)
    p.add_argument("--window-size", type=int, default=10)
    p.add_argument("--max-steps-episode", type=int, default=2000)
    p.add_argument("--eval-episodes", type=int, default=12)
    p.add_argument("--device", default="auto")
    p.add_argument("--reward-correct", type=float, default=None)
    p.add_argument("--reward-fp", type=float, default=None)
    p.add_argument("--reward-fn", type=float, default=None)
    p.add_argument("--reward-observe", type=float, default=None)
    return p.parse_args()


def _resolve_device(requested: str) -> str:
    requested = (requested or "auto").lower().strip()
    try:
        import torch

        cuda_ok = bool(getattr(torch, "cuda", None)) and torch.cuda.is_available()
    except Exception:
        return "cpu"
    if requested == "auto":
        return "cuda" if cuda_ok else "cpu"
    if requested.startswith("cuda") and not cuda_ok:
        return "cpu"
    return requested


def _build_reward_config(args: argparse.Namespace) -> GatewayRewardConfig:
    base = default_fl_reward_config()
    overrides = {
        "correct_reward": args.reward_correct,
        "false_positive_penalty": args.reward_fp,
        "false_negative_penalty": args.reward_fn,
        "observe_cost": args.reward_observe,
    }
    if all(v is None for v in overrides.values()):
        return base
    vals = {
        "correct_reward": float(base.correct_reward),
        "false_positive_penalty": float(base.false_positive_penalty),
        "false_negative_penalty": float(base.false_negative_penalty),
        "observe_cost": float(base.observe_cost),
    }
    for k, v in overrides.items():
        if v is not None:
            if float(v) <= 0.0:
                raise SystemExit(f"--reward-* must be positive; got {v} for {k}")
            vals[k] = float(v)
    return GatewayRewardConfig(**vals)


def _stable_seed_offset(value: str, modulo: int = 9973) -> int:
    import hashlib

    digest = hashlib.sha256(str(value).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % int(modulo)


def _evaluate_one_client_with_state_dict(
    *,
    algo: str,
    state_dict: Dict[str, Any],
    cid: str,
    client_slot: int,
    n_slots: int,
    device_data_test: Dict[str, Any],
    device_meta: Dict[str, Dict[str, Any]],
    feature_cols: List[str],
    window_size: int,
    max_steps_episode: int,
    n_episodes: int,
    seed: int,
    device: str,
    reward_config: GatewayRewardConfig,
) -> Dict[str, Any]:
    from stable_baselines3 import A2C, DQN, PPO

    cls_map = {"DQN": DQN, "PPO": PPO, "A2C": A2C}
    Cls = cls_map[algo]

    _devs, gw = build_gateway_pool(
        device_data_test, [cid], device_meta, weighted=False
    )
    env = IoTEnv(
        gw,
        window_size=int(window_size),
        max_steps=int(max_steps_episode),
        feature_cols=list(feature_cols),
        reward_config=reward_config,
        federated_device_oh_pad=int(n_slots),
        federated_client_slot=int(client_slot),
    )
    if algo == "DQN":
        model = DQN(
            "MlpPolicy",
            env,
            verbose=0,
            seed=int(seed),
            device=str(device),
            policy_kwargs={"net_arch": list(NET_ARCH)},
            learning_rate=1e-4,
            buffer_size=1000,
            learning_starts=10_000,
        )
    elif algo == "PPO":
        model = PPO(
            "MlpPolicy",
            env,
            verbose=0,
            seed=int(seed),
            device=str(device),
            policy_kwargs={"net_arch": list(NET_ARCH)},
            learning_rate=3e-4,
            n_steps=256,
            batch_size=64,
            n_epochs=1,
            ent_coef=0.0,
        )
    else:
        model = A2C(
            "MlpPolicy",
            env,
            verbose=0,
            seed=int(seed),
            device=str(device),
            policy_kwargs={"net_arch": list(NET_ARCH)},
            learning_rate=7e-4,
            n_steps=5,
            ent_coef=0.0,
        )
    model.policy.load_state_dict(state_dict, strict=True)
    if algo == "DQN":
        model.q_net_target.load_state_dict(model.q_net.state_dict())

    counts = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
    action_counts = {0: 0, 1: 0, 2: 0}
    observe_before: List[int] = []
    ep_rewards: List[float] = []
    guard_tally = empty_guard_tally()
    for ep in range(int(n_episodes)):
        obs, _ = env.reset(seed=int(seed) + ep + _stable_seed_offset(cid))
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _r, terminated, _trunc, info = env.step(int(action))
            act = int(info.get("action", int(action)))
            action_counts[act] = action_counts.get(act, 0) + 1
            accumulate_guard_step(guard_tally, info)
            if info.get("guard_step") == "accepted_decision" and "classification" in info:
                tag = info["classification"]
                if tag in counts:
                    counts[tag] += 1
                if "n_observe_before_decision" in info:
                    observe_before.append(int(info["n_observe_before_decision"]))
            if terminated and "episode_reward" in info:
                ep_rewards.append(float(info["episode_reward"]))
            done = bool(terminated)
    n_dec = int(sum(counts.values()))
    n_steps = int(sum(action_counts.values()))
    extras = {
        "n_decisions": n_dec,
        "action_benign_count": int(action_counts.get(0, 0)),
        "action_malicious_count": int(action_counts.get(1, 0)),
        "action_observe_count": int(action_counts.get(2, 0)),
        "observe_action_rate": (
            float(action_counts.get(2, 0)) / float(n_steps) if n_steps else 0.0
        ),
        "mean_observe_before_decision": (
            float(np.mean(observe_before)) if observe_before else 0.0
        ),
        "mean_episode_reward": float(np.mean(ep_rewards)) if ep_rewards else 0.0,
        **guard_tally_report(guard_tally),
    }
    return per_client_metrics_from_counts(
        client_id=cid,
        counts=counts,
        n_test_samples=n_dec,
        extras=extras,
    )


def main() -> int:
    args = parse_args()
    device = _resolve_device(args.device)
    cohort = resolve_cohort(args)
    print(
        f"[local_only_drl] cohort = {cohort.cohort_summary['profile_breakdown']} "
        f"({cohort.cohort_summary['n_selected_clients']} clients) "
        f"algo={args.algo} device={device}",
        flush=True,
    )
    device_data_train, _device_data_val, device_data_test, device_meta, _scaler = (
        build_scaled_device_splits(cohort.selected_clients, cohort.feature_cols)
    )
    reward_config = _build_reward_config(args)

    sorted_ids = sorted(cohort.selected_client_ids)
    slot_by_client = {cid: i for i, cid in enumerate(sorted_ids)}
    n_slots = len(sorted_ids)

    started = time.time()
    per_client: List[Dict[str, Any]] = []
    train_meta: Dict[str, Dict[str, Any]] = {}
    for idx, cid in enumerate(sorted_ids, start=1):
        print(
            f"[local_only_drl] {idx}/{n_slots} train+eval client {cid}",
            flush=True,
        )
        local_seed = int(args.seed) + 1009 * idx + _stable_seed_offset(cid)
        dr = train_one_client_sb3_fedavg(
            client_id=cid,
            device_data_train=device_data_train,
            device_meta=device_meta,
            feature_cols=cohort.feature_cols,
            algo=args.algo,
            client_slot=slot_by_client[cid],
            n_client_slots=n_slots,
            initial_policy_state_dict=None,
            device=device,
            seed=int(local_seed),
            total_timesteps=int(args.timesteps),
            window_size=int(args.window_size),
            max_steps_episode=int(args.max_steps_episode),
            reward_config=reward_config,
        )
        train_meta[cid] = {
            "n_train_samples": int(dr.get("n_train_samples", 0)),
            "augment_used": bool(dr.get("augment_used", False)),
        }
        eval_row = _evaluate_one_client_with_state_dict(
            algo=args.algo,
            state_dict=dr["state_dict"],
            cid=cid,
            client_slot=slot_by_client[cid],
            n_slots=n_slots,
            device_data_test=device_data_test,
            device_meta=device_meta,
            feature_cols=cohort.feature_cols,
            window_size=int(args.window_size),
            max_steps_episode=int(args.max_steps_episode),
            n_episodes=int(args.eval_episodes),
            seed=int(args.seed),
            device=device,
            reward_config=reward_config,
        )
        per_client.append(eval_row)

    summary = aggregate_per_client_metrics(per_client)
    elapsed = time.time() - started
    extra = {
        "algo": args.algo,
        "timesteps": int(args.timesteps),
        "device": device,
        "split_train_frac": 0.7,
        "split_val_frac": 0.15,
        "n_features": len(cohort.feature_cols),
        "train_meta": train_meta,
        "reward_config": {
            "correct_reward": float(reward_config.correct_reward),
            "false_positive_penalty": float(reward_config.false_positive_penalty),
            "false_negative_penalty": float(reward_config.false_negative_penalty),
            "observe_cost": float(reward_config.observe_cost),
        },
    }
    json_path, md_path = write_baseline_report(
        approach=f"Local-only DRL ({args.algo})",
        family=f"local_only_drl_{args.algo.lower()}",
        args=args,
        cohort=cohort,
        summary=summary,
        per_client=per_client,
        extra=extra,
        elapsed_seconds=elapsed,
    )
    stamped_summary_print(f"local_only_drl_{args.algo}", summary, elapsed)
    print(f"[local_only_drl] wrote {json_path.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"[local_only_drl] wrote {md_path.relative_to(PROJECT_ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
