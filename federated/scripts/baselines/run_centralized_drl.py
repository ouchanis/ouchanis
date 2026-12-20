"""Approach #2 — Centralized DRL baseline.

Defense framing: a single Stable-Baselines3 agent (DQN by default) trained on
a Gateway that pools every selected client's traffic at the *cloud* — no
federation, no privacy preserved. Answers the "which DRL algorithm is best
for the malware detection / decision task?" row of the baseline-table
screenshot when run with multiple ``--algos``.

Pipeline
--------
1. ``partition_by_src_ip`` → ``select_useful_clients`` (same contract as the
   federated runs so per-client metrics line up with the HFL final-test
   reports).
2. ``build_scaled_device_splits`` (same temporal 70/15/15 split, scaler fit
   on pooled train).
3. Build a *single* :class:`~federated.drl_gateway.env.IoTEnv` whose Gateway
   contains every selected client's :class:`IoTDevice`. No federated
   client-slot one-hot is set: the agent sees the *real* device index in
   the observation, which matches a centrally-trained gateway.
4. Train one SB3 model per ``--algos`` for ``--timesteps`` env steps, then
   evaluate per-client on the **test** split.

Run from repo root:

    python federated/scripts/baselines/run_centralized_drl.py --algos DQN
    python federated/scripts/baselines/run_centralized_drl.py \
        --algos DQN PPO A2C --timesteps 200000 --tag thesis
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
from federated.drl_gateway.env import (
    GatewayRewardConfig,
    IoTEnv,
    accumulate_guard_step,
    build_gateway_pool,
    empty_guard_tally,
    guard_tally_report,
)
from federated.drl_gateway.evaluate import per_client_metrics_from_counts
from federated.drl_gateway.fl_dqn_defaults import NET_ARCH, default_fl_reward_config
from federated.drl_gateway.prep import build_scaled_device_splits


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Centralized DRL baseline (single SB3 agent on pooled gateway).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_cohort_args(p)
    p.add_argument(
        "--algos",
        nargs="+",
        default=["DQN"],
        help="SB3 algorithms to train back-to-back: any of DQN, PPO, A2C.",
    )
    p.add_argument("--timesteps", type=int, default=100_000)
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
        print(f"[centralized_drl] {requested!r} requested but CUDA unavailable; using cpu.", flush=True)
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
                raise SystemExit(f"--reward-* values must be positive; got {v} for {k}")
            vals[k] = float(v)
    return GatewayRewardConfig(**vals)


def _build_device_meta(selected_clients: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    meta: Dict[str, Dict[str, Any]] = {}
    for cid, df in selected_clients.items():
        meta[cid] = {
            "name": f"Device_{str(cid).replace('.', '_').replace(':', '_')}",
            "attack_prob": float(df["label"].mean()) if "label" in df.columns else 0.5,
        }
    return meta


def _train_centralized_sb3(
    algo: str,
    *,
    train_pool_data: Dict[str, Any],
    client_order: List[str],
    device_meta: Dict[str, Dict[str, Any]],
    feature_cols: List[str],
    reward_config: GatewayRewardConfig,
    window_size: int,
    max_steps_episode: int,
    timesteps: int,
    seed: int,
    device: str,
):
    from stable_baselines3 import A2C, DQN, PPO

    cls_map = {"DQN": DQN, "PPO": PPO, "A2C": A2C}
    Cls = cls_map[algo]
    _devices, gw = build_gateway_pool(
        train_pool_data, client_order, device_meta, weighted=False
    )
    env = IoTEnv(
        gw,
        window_size=int(window_size),
        max_steps=int(max_steps_episode),
        feature_cols=list(feature_cols),
        reward_config=reward_config,
    )
    base_kw: Dict[str, Any] = dict(
        policy="MlpPolicy",
        env=env,
        verbose=0,
        seed=int(seed),
        device=str(device),
        policy_kwargs={"net_arch": list(NET_ARCH)},
        gamma=0.99,
    )
    if algo == "DQN":
        ts = int(timesteps)
        # Cap buffer at the *training budget itself* (not 200 k). On Kaggle
        # CPU notebooks with 13 GB RAM, a 200 k-entry buffer with a 14-feature
        # × window=10 = 140-dim observation plus next-state copy plus the
        # double-DQN target net allocations can push the kernel into OOM
        # before learn() even starts (centralized_drl exit 1 in the
        # 2026-06-04 sweep). Sizing the buffer to ``ts`` keeps every
        # transition we'll see while halving the peak memory footprint.
        buffer_cap = min(120_000, max(20_000, ts))
        model = DQN(
            learning_rate=5e-4,
            buffer_size=int(buffer_cap),
            learning_starts=int(max(800, min(ts // 10, 5_000))),
            batch_size=256,
            tau=0.005,
            target_update_interval=1,
            train_freq=4,
            gradient_steps=2,
            exploration_fraction=0.55,
            exploration_final_eps=0.08,
            max_grad_norm=10.0,
            optimize_memory_usage=False,
            **base_kw,
        )
    elif algo == "PPO":
        n_steps = min(2048, max(256, int(timesteps) // 8))
        if n_steps > int(timesteps):
            n_steps = max(64, min(int(timesteps), 256))
        model = PPO(
            learning_rate=3e-4,
            n_steps=int(n_steps),
            batch_size=min(256, int(n_steps)),
            n_epochs=10,
            gae_lambda=0.95,
            clip_range=0.2,
            clip_range_vf=0.2,
            ent_coef=0.01,
            vf_coef=0.5,
            target_kl=0.05,
            max_grad_norm=0.5,
            **base_kw,
        )
    elif algo == "A2C":
        model = A2C(
            learning_rate=7e-4,
            n_steps=5,
            gae_lambda=1.0,
            ent_coef=0.0,
            vf_coef=0.5,
            max_grad_norm=0.5,
            **base_kw,
        )
    else:
        raise SystemExit(f"Unknown algo: {algo!r}")

    from federated.runtime import progress_bar_enabled

    model.learn(total_timesteps=int(timesteps), progress_bar=progress_bar_enabled())
    return model


def _evaluate_per_client(
    model,
    *,
    device_data_test: Dict[str, Any],
    device_meta: Dict[str, Dict[str, Any]],
    feature_cols: List[str],
    client_ids: List[str],
    window_size: int,
    max_steps_episode: int,
    n_episodes: int,
    seed: int,
    reward_config: GatewayRewardConfig,
) -> List[Dict[str, Any]]:
    """Roll the trained centralized model out on each client's test gateway.

    The training env was built with a pooled gateway over ``len(client_ids)``
    devices, so its observation includes a ``len(client_ids)``-wide device
    one-hot. A naive eval env built with a single-device gateway would
    instead emit a 1-wide one-hot and SB3.predict would raise
    ``ValueError: Unexpected observation shape (...) please use (...)``.
    We therefore build the eval env with ``federated_device_oh_pad =
    len(client_ids)`` and pin ``federated_client_slot`` to *this* client's
    position in ``client_ids`` so the one-hot bit matches what the model
    saw at training time for this same device.
    """
    n_slots = max(1, len(client_ids))
    slot_by_client = {cid: idx for idx, cid in enumerate(client_ids)}
    rows: List[Dict[str, Any]] = []
    for cid in client_ids:
        if cid not in device_data_test or len(device_data_test[cid]) == 0:
            continue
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
            federated_client_slot=int(slot_by_client[cid]),
        )
        counts = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
        action_counts = {0: 0, 1: 0, 2: 0}
        observe_before: List[int] = []
        ep_rewards: List[float] = []
        guard_tally = empty_guard_tally()
        for ep in range(int(n_episodes)):
            obs, _ = env.reset(seed=int(seed) + ep)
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
            "mean_episode_reward": (
                float(np.mean(ep_rewards)) if ep_rewards else 0.0
            ),
            **guard_tally_report(guard_tally),
        }
        rows.append(
            per_client_metrics_from_counts(
                client_id=cid,
                counts=counts,
                n_test_samples=n_dec,
                extras=extras,
            )
        )
    return rows


def main() -> int:
    args = parse_args()
    args.algos = [a.upper().strip() for a in args.algos]
    for a in args.algos:
        if a not in {"DQN", "PPO", "A2C"}:
            raise SystemExit(f"Unknown algo {a!r}; pick from DQN, PPO, A2C.")

    device = _resolve_device(args.device)
    cohort = resolve_cohort(args)
    print(
        f"[centralized_drl] cohort = {cohort.cohort_summary['profile_breakdown']} "
        f"({cohort.cohort_summary['n_selected_clients']} clients) device={device}",
        flush=True,
    )

    device_data_train, _device_data_val, device_data_test, device_meta, _scaler = (
        build_scaled_device_splits(cohort.selected_clients, cohort.feature_cols)
    )
    reward_config = _build_reward_config(args)

    last_summary: Dict[str, Any] = {}
    last_per_client: List[Dict[str, Any]] = []
    last_extra: Dict[str, Any] = {}
    last_elapsed: float = 0.0

    for algo in args.algos:
        started = time.time()
        print(f"[centralized_drl] training {algo} for {args.timesteps} steps ...", flush=True)
        model = _train_centralized_sb3(
            algo,
            train_pool_data=device_data_train,
            client_order=list(cohort.selected_client_ids),
            device_meta=device_meta,
            feature_cols=cohort.feature_cols,
            reward_config=reward_config,
            window_size=int(args.window_size),
            max_steps_episode=int(args.max_steps_episode),
            timesteps=int(args.timesteps),
            seed=int(args.seed),
            device=device,
        )
        per_client = _evaluate_per_client(
            model,
            device_data_test=device_data_test,
            device_meta=device_meta,
            feature_cols=cohort.feature_cols,
            client_ids=list(cohort.selected_client_ids),
            window_size=int(args.window_size),
            max_steps_episode=int(args.max_steps_episode),
            n_episodes=int(args.eval_episodes),
            seed=int(args.seed),
            reward_config=reward_config,
        )
        summary = aggregate_per_client_metrics(per_client)
        elapsed = time.time() - started
        extra = {
            "algo": algo,
            "timesteps": int(args.timesteps),
            "reward_config": {
                "correct_reward": float(reward_config.correct_reward),
                "false_positive_penalty": float(reward_config.false_positive_penalty),
                "false_negative_penalty": float(reward_config.false_negative_penalty),
                "observe_cost": float(reward_config.observe_cost),
            },
            "device": device,
            "split_train_frac": 0.7,
            "split_val_frac": 0.15,
            "n_features": len(cohort.feature_cols),
        }
        # Append the algo to the run tag so multi-algo invocations don't overwrite.
        local_args = argparse.Namespace(**vars(args))
        local_args.tag = (args.tag + "_" if args.tag else "") + algo.lower()
        json_path, md_path = write_baseline_report(
            approach=f"Centralized DRL ({algo})",
            family=f"centralized_drl_{algo.lower()}",
            args=local_args,
            cohort=cohort,
            summary=summary,
            per_client=per_client,
            extra=extra,
            elapsed_seconds=elapsed,
        )
        stamped_summary_print(f"centralized_drl_{algo}", summary, elapsed)
        print(f"[centralized_drl] wrote {json_path.relative_to(PROJECT_ROOT)}", flush=True)
        print(f"[centralized_drl] wrote {md_path.relative_to(PROJECT_ROOT)}", flush=True)

        last_summary = summary
        last_per_client = per_client
        last_extra = extra
        last_elapsed = elapsed
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
