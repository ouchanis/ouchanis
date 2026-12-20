"""Approach #4 — FedAvg + DRL baseline (vanilla, no clustering).

Defense framing: "does plain federation help over local-only training?".
Wraps :func:`federated.orchestration.hfl_simulation.run_training_loop` with
``local_model='drl_dqn'`` (or other SB3 tag), ``cluster_strategy='none'``,
no profile clustering, no minority-class augmentation. This is the *honest*
non-IID FedAvg policy-averaging row that the literature predicts will be
unstable on this cohort — the script exists so the comparison against the
HFL+DRL row (which adds clustering + augmentation) is reproducible.

Run from repo root:

    python federated/scripts/baselines/run_fedavg_drl.py
    python federated/scripts/baselines/run_fedavg_drl.py \
        --algo dqn --rounds 3 --drl-local-timesteps 30000 --tag thesis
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
        description="Vanilla FedAvg + DRL baseline (no clustering, no augmentation).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_cohort_args(p)
    p.add_argument(
        "--algo",
        default="dqn",
        choices=["dqn", "ppo", "a2c"],
        help="SB3 algorithm; FedAvg is applied to its policy state_dict.",
    )
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--drl-local-timesteps", type=int, default=20_000)
    p.add_argument("--drl-window-size", type=int, default=REVISION_WINDOW)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument(
        "--revision-protocol",
        action="store_true",
        help=(
            "Seeds 0,1,2,3,42, 30 rounds, 50,000 local environment steps, "
            "and a pooled true-negative count after every round."
        ),
    )
    p.add_argument("--log-round-counts", action="store_true")
    p.add_argument("--no-round-counts", action="store_true")
    p.add_argument("--log-state-dependence", action="store_true")
    p.add_argument("--no-state-dependence", action="store_true")
    p.add_argument("--drl-max-steps-episode", type=int, default=2000)
    p.add_argument("--drl-eval-episodes", type=int, default=12)
    p.add_argument("--n-fogs", type=int, default=1)
    p.add_argument("--device", default="auto")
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


def main() -> int:
    args = parse_args()
    device = _resolve_device(args.device)
    apply_federated_revision(args, plain_fedavg=True)
    if args.no_round_counts:
        args.log_round_counts = False
    if getattr(args, "no_state_dependence", False):
        args.log_state_dependence = False
    seeds = resolve_seeds(args)
    cohort = resolve_cohort(args)
    print(
        f"[fedavg_drl] cohort = {cohort.cohort_summary['profile_breakdown']} "
        f"({cohort.cohort_summary['n_selected_clients']} clients) "
        f"algo={args.algo.upper()} rounds={args.rounds} device={device} "
        f"seeds={seeds}",
        flush=True,
    )
    records = []
    for seed in seeds:
        args.seed = int(seed)
        records.append(_run_one(args, cohort, device))
    if len(records) > 1 or args.revision_protocol:
        tag = args.tag or "revision"
        summary_path = (
            PROJECT_ROOT
            / "reports"
            / "baselines"
            / f"revision_fedavg_drl_{args.algo.lower()}_{tag}_multiseed.json"
        )
        payload = {
            "family": f"fedavg_drl_{args.algo.lower()}",
            "budget": budget_block(
                unit="environment_steps",
                rounds=int(args.rounds),
                local_amount=int(args.drl_local_timesteps),
                note=(
                    "Local amount is environment steps per client per round. "
                    "It is not a supervised epoch budget. "
                    "true_negative_curves are pooled test counts of the "
                    "averaged policy after each round."
                ),
            ),
            "window": int(args.drl_window_size),
            "seeds": seeds,
            "records": records,
            "aggregate": summarize_records(records, METRIC_KEYS),
        }
        write_multiseed_summary(summary_path, payload)
        print(f"[fedavg_drl] wrote {summary_path.relative_to(PROJECT_ROOT)}", flush=True)
    return 0


def _run_one(args, cohort, device: str) -> dict:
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
        cluster_strategy="none",
        drl_local_timesteps=int(args.drl_local_timesteps),
        drl_window_size=int(args.drl_window_size),
        drl_max_steps_episode=int(args.drl_max_steps_episode),
        drl_eval_episodes=int(args.drl_eval_episodes),
        drl_best_local_baseline=False,
        drl_personalize_finetune_timesteps=0,
        drl_augment_target_minority_frac=0.0,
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
        "cluster_strategy": "none",
        "drl_augment_target_minority_frac": 0.0,
        "n_features": int(summary.get("global_feature_dim", 0)),
        "true_negative_curve": true_negative_curve(summary.get("round_logs") or []),
        "state_dependence_curve": state_dependence_curve(summary.get("round_logs") or []),
        "budget_unit": "environment_steps",
    }
    json_path, md_path = write_baseline_report(
        approach=f"FedAvg + DRL ({args.algo.upper()})",
        family=f"fedavg_drl_{args.algo.lower()}",
        args=args,
        cohort=cohort,
        summary=test_summary,
        per_client=per_client,
        extra=extra,
        elapsed_seconds=elapsed,
    )
    stamped_summary_print(f"fedavg_drl_{args.algo}", test_summary, elapsed)
    print(f"[fedavg_drl] wrote {json_path.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"[fedavg_drl] wrote {md_path.relative_to(PROJECT_ROOT)}", flush=True)
    return {
        "seed": int(args.seed),
        "report_path": str(json_path),
        "summary": test_summary,
        "per_client": per_client,
        "true_negative_curve": extra["true_negative_curve"],
        "state_dependence_curve": extra["state_dependence_curve"],
    }


if __name__ == "__main__":
    raise SystemExit(main())
