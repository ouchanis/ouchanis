"""Approach #6 — HFL + DRL (the main approach).

Defense framing: "does combining hierarchical FL with DRL improve malware
detection?". Wraps
:func:`federated.orchestration.hfl_simulation.run_training_loop` with the
heterogeneity fixes documented in
``reports/phase4/client_traffic_stats.md`` turned **on by default**:

- ``--mode realistic_balanced`` caps single-class clients at
  ``one_class_to_mixed_ratio * n_mixed`` so FedAvg has enough mixed-client
  signal to avoid the always-classify-malicious collapse on this cohort.
- ``--cluster-strategy profile`` keeps a separate averaged policy per
  behavior cluster (mixed / malicious-only / benign-only); each client
  receives and is evaluated by its own cluster's policy.
- ``--drl-augment-target-minority-frac 0.4`` enables the Phase-5
  fog-shared minority-class augmentation: each one-class client's local
  training gateway gets a *second* IoTDevice streaming a stratified
  blend of the rest of the fog's flows, so the SB3 agent actually sees
  both classes during training. The federated client-slot one-hot is
  unchanged so FedAvg upstream is preserved.
- ``--drl-personalize-finetune-timesteps 3000`` briefly fine-tunes the
  averaged policy on each client's own train split before evaluation.

Run from repo root:

    # Defense-grade run (CPU-friendly defaults)
    python federated/scripts/baselines/run_hfl_drl.py

    # GPU run with longer training
    python federated/scripts/baselines/run_hfl_drl.py \
        --device auto --rounds 3 --drl-local-timesteps 50000 --tag thesis

Pass ``--no-augment``, ``--no-cluster``, or ``--mode realistic`` to
ablate each of the heterogeneity fixes individually.

``--revision-protocol`` reruns the same cohort and window over seeds
``0 1 2 3 42`` for 30 rounds and 50,000 environment steps per client
per round. It writes a new multi-seed summary and does not replace
the seed-42 baseline files. The per-round true-negative curve is
recorded only for plain FedAvg (clustering and augmentation off).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from federated.scripts.baselines._common import (
    PROJECT_ROOT,
    add_cohort_args,
    resolve_cohort,
    stamped_summary_print,
    write_baseline_report,
)
from federated.drl_gateway.state_dependence import state_dependence_curve
from federated.orchestration.hfl_simulation import run_training_loop
from federated.revision_protocol import (
    METRIC_KEYS,
    REVISION_WINDOW,
    apply_federated_revision,
    budget_block,
    resolve_seeds,
    summarize_records,
    true_negative_curve,
    write_multiseed_summary,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="HFL + DRL (clustered FedAvg + minority-class augmentation).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_cohort_args(p)
    p.set_defaults(mode="realistic_balanced", one_class_to_mixed_ratio=1.5)
    p.add_argument(
        "--algo",
        default="dqn",
        choices=["dqn", "ppo", "a2c"],
        help="SB3 algorithm; FedAvg is applied to its policy state_dict.",
    )
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--drl-local-timesteps", type=int, default=20_000)
    p.add_argument("--drl-window-size", type=int, default=REVISION_WINDOW)
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Training seeds. Repeat the run once per seed and write a summary.",
    )
    p.add_argument(
        "--revision-protocol",
        action="store_true",
        help=(
            "Use the revision seed list, 30 rounds, and 50,000 local "
            "environment steps unless those flags were set explicitly."
        ),
    )
    p.add_argument(
        "--log-round-counts",
        action="store_true",
        help="Evaluate pooled test counts after every plain-FedAvg round.",
    )
    p.add_argument(
        "--no-round-counts",
        action="store_true",
        help="Do not record the per-round true-negative curve.",
    )
    p.add_argument(
        "--log-state-dependence",
        action="store_true",
        help="Score each local policy on a fixed probe before aggregation.",
    )
    p.add_argument(
        "--no-state-dependence",
        action="store_true",
        help="Do not record the pre-aggregation state-dependence probe.",
    )
    p.add_argument("--drl-max-steps-episode", type=int, default=2000)
    p.add_argument("--drl-eval-episodes", type=int, default=12)
    p.add_argument("--n-fogs", type=int, default=1)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--cluster-strategy",
        default="profile",
        choices=["none", "profile"],
        help="Profile clustering keeps a separate FedAvg policy per behavior "
        "cluster. Use --no-cluster to ablate.",
    )
    p.add_argument(
        "--no-cluster",
        action="store_true",
        help="Shortcut for --cluster-strategy=none (ablation).",
    )
    p.add_argument(
        "--drl-augment-target-minority-frac",
        type=float,
        default=0.4,
        help="Target minority-class fraction in augmented streams. 0 disables.",
    )
    p.add_argument(
        "--drl-augment-max-rows",
        type=int,
        default=5_000,
    )
    p.add_argument(
        "--drl-augment-pool-scope",
        default="fog",
        choices=["fog", "cohort"],
    )
    p.add_argument(
        "--no-augment",
        action="store_true",
        help="Shortcut for --drl-augment-target-minority-frac 0 (ablation).",
    )
    p.add_argument(
        "--drl-personalize-finetune-timesteps",
        type=int,
        default=3000,
        help="Per-client fine-tune budget after FedAvg, before evaluation. 0 disables.",
    )
    p.add_argument("--reward-correct", type=float, default=None)
    p.add_argument("--reward-fp", type=float, default=None)
    p.add_argument("--reward-fn", type=float, default=None)
    p.add_argument("--reward-observe", type=float, default=None)
    p.add_argument(
        "--prox-mu",
        type=float,
        default=0.0,
        help="FedProx weight on the DRL policy. 0 keeps plain FedAvg.",
    )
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


def _build_reward_config(args: argparse.Namespace):
    from federated.drl_gateway.env import GatewayRewardConfig
    from federated.drl_gateway.fl_dqn_defaults import default_fl_reward_config

    overrides = {
        "correct_reward": args.reward_correct,
        "false_positive_penalty": args.reward_fp,
        "false_negative_penalty": args.reward_fn,
        "observe_cost": args.reward_observe,
    }
    if all(v is None for v in overrides.values()):
        return None
    base = default_fl_reward_config()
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


def main() -> int:
    args = parse_args()
    device = _resolve_device(args.device)
    if args.no_cluster:
        args.cluster_strategy = "none"
    if args.no_augment:
        args.drl_augment_target_minority_frac = 0.0
    plain_fedavg = (
        str(args.cluster_strategy) == "none"
        and float(args.drl_augment_target_minority_frac) == 0.0
    )
    apply_federated_revision(args, plain_fedavg=plain_fedavg)
    if args.no_round_counts:
        args.log_round_counts = False
    if args.no_state_dependence:
        args.log_state_dependence = False
    seeds = resolve_seeds(args)

    cohort = resolve_cohort(args)
    print(
        f"[hfl_drl] cohort = {cohort.cohort_summary['profile_breakdown']} "
        f"({cohort.cohort_summary['n_selected_clients']} clients) "
        f"algo={args.algo.upper()} rounds={args.rounds} device={device}",
        flush=True,
    )
    print(
        f"[hfl_drl] cluster_strategy={args.cluster_strategy} "
        f"augment_target_minority_frac={args.drl_augment_target_minority_frac} "
        f"personalize_finetune_ts={args.drl_personalize_finetune_timesteps}",
        flush=True,
    )

    reward_config = _build_reward_config(args)
    records = []
    for seed in seeds:
        args.seed = int(seed)
        records.append(_run_one(args, cohort, device, reward_config))
    if len(records) > 1 or args.revision_protocol:
        tag = args.tag or "revision"
        summary_path = (
            PROJECT_ROOT
            / "reports"
            / "baselines"
            / f"revision_hfl_drl_{args.algo.lower()}_{tag}_multiseed.json"
        )
        payload = {
            "family": f"hfl_drl_{args.algo.lower()}",
            "budget": budget_block(
                unit="environment_steps",
                rounds=int(args.rounds),
                local_amount=int(args.drl_local_timesteps),
                note=(
                    "Local amount is environment steps per client per round. "
                    "It is not a supervised epoch budget."
                ),
            ),
            "window": int(args.drl_window_size),
            "seeds": seeds,
            "records": records,
            "aggregate": summarize_records(records, METRIC_KEYS),
        }
        write_multiseed_summary(summary_path, payload)
        print(f"[hfl_drl] wrote {summary_path.relative_to(PROJECT_ROOT)}", flush=True)
    return 0


def _run_one(args, cohort, device: str, reward_config) -> dict:
    print(
        f"[hfl_drl] seed={int(args.seed)} rounds={int(args.rounds)} "
        f"local_steps={int(args.drl_local_timesteps)}",
        flush=True,
    )
    started = time.time()
    result = run_training_loop(
        mode=str(args.mode),
        min_flows=int(args.min_flows),
        n_fogs=int(args.n_fogs),
        max_clients=int(args.max_clients),
        local_epochs=1,
        rounds=int(args.rounds),
        learning_rate=1e-4,
        batch_size=128,
        device=device,
        seed=int(args.seed),
        aggregator="fedprox" if float(args.prox_mu) > 0.0 else "fedavg",
        prox_mu=float(args.prox_mu),
        availability_profile="none",
        min_active_clients=1,
        local_model=f"drl_{args.algo.lower()}",
        cluster_strategy=str(args.cluster_strategy),
        drl_local_timesteps=int(args.drl_local_timesteps),
        drl_window_size=int(args.drl_window_size),
        drl_max_steps_episode=int(args.drl_max_steps_episode),
        drl_eval_episodes=int(args.drl_eval_episodes),
        drl_reward_config=reward_config,
        drl_best_local_baseline=True,
        drl_personalize_finetune_timesteps=int(args.drl_personalize_finetune_timesteps),
        drl_augment_target_minority_frac=float(args.drl_augment_target_minority_frac),
        drl_augment_max_rows=int(args.drl_augment_max_rows),
        drl_augment_pool_scope=str(args.drl_augment_pool_scope),
        one_class_to_mixed_ratio=float(args.one_class_to_mixed_ratio),
        log_round_test_counts=bool(args.log_round_counts),
        log_state_dependence=bool(args.log_state_dependence),
    )
    elapsed = time.time() - started
    summary = result["summary"]
    test_summary = summary["final_global_test_summary"]
    per_client = list(summary.get("final_global_test_metrics") or [])

    extra = {
        "training_loop_report_path": str(result["report_path"]),
        "rounds": int(args.rounds),
        "algo": args.algo.upper(),
        "drl_local_timesteps": int(args.drl_local_timesteps),
        "device": device,
        "cluster_strategy": str(args.cluster_strategy),
        "drl_augment_target_minority_frac": float(args.drl_augment_target_minority_frac),
        "drl_augment_max_rows": int(args.drl_augment_max_rows),
        "drl_augment_pool_scope": str(args.drl_augment_pool_scope),
        "drl_personalize_finetune_timesteps": int(
            args.drl_personalize_finetune_timesteps
        ),
        "drl_policy_baselines": summary.get("drl_policy_baselines"),
        "n_features": int(summary.get("global_feature_dim", 0)),
        "client_cluster_by_id": summary.get("client_cluster_by_id"),
        "true_negative_curve": true_negative_curve(summary.get("round_logs") or []),
        "state_dependence_curve": state_dependence_curve(summary.get("round_logs") or []),
        "budget_unit": "environment_steps",
    }
    json_path, md_path = write_baseline_report(
        approach=f"HFL + DRL ({args.algo.upper()})",
        family=f"hfl_drl_{args.algo.lower()}",
        args=args,
        cohort=cohort,
        summary=test_summary,
        per_client=per_client,
        extra=extra,
        elapsed_seconds=elapsed,
    )
    stamped_summary_print(f"hfl_drl_{args.algo}", test_summary, elapsed)
    print(f"[hfl_drl] wrote {json_path.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"[hfl_drl] wrote {md_path.relative_to(PROJECT_ROOT)}", flush=True)
    curve = extra["true_negative_curve"]
    return {
        "seed": int(args.seed),
        "report_path": str(json_path),
        "summary": test_summary,
        "per_client": per_client,
        "true_negative_curve": curve,
        "state_dependence_curve": extra["state_dependence_curve"],
    }


if __name__ == "__main__":
    raise SystemExit(main())
