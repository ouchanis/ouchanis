"""FedProx sweep on the DRL trainer that collapsed.

The cloud still averages with FedAvg. ``prox_mu`` is the client-side penalty
toward the broadcast policy. The values are the ones named in the review.
``mu=0`` is plain FedAvg and is not retrained here. The supervised sweep
stays a separate result.

Without ``--execute`` this only writes the schedule.

    python federated/scripts/baselines/run_fedprox_drl_sweep.py
    python federated/scripts/baselines/run_fedprox_drl_sweep.py --execute --revision-protocol
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from federated.revision_protocol import REVISION_SEEDS
from federated.skew import smallest_kappa_at_zero_specificity

# Same grid the supervised sweep used. Zero is the plain-FedAvg reference.
PROX_MUS: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DRL FedProx mu sweep.")
    parser.add_argument("--mode", default="realistic_balanced")
    parser.add_argument("--max-clients", type=int, default=8)
    parser.add_argument("--min-flows", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(REVISION_SEEDS))
    parser.add_argument("--mus", type=float, nargs="+", default=list(PROX_MUS))
    parser.add_argument("--revision-protocol", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--drl-local-timesteps", type=int, default=None)
    parser.add_argument("--drl-max-steps-episode", type=int, default=2000)
    parser.add_argument("--drl-eval-episodes", type=int, default=12)
    parser.add_argument("--tag", default="")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def _specificity(summary: Dict[str, Any]) -> float | None:
    test_summary = (summary or {}).get("final_global_test_summary") or {}
    value = test_summary.get("micro_test_specificity")
    if value is None:
        return None
    return float(value)


def execute_sweep(args: argparse.Namespace) -> Dict[str, Any]:
    from federated.orchestration.hfl_simulation import run_training_loop
    from federated.revision_protocol import REVISION_DRL_LOCAL_TIMESTEPS, REVISION_FED_ROUNDS

    rounds = int(args.rounds if args.rounds is not None else (
        REVISION_FED_ROUNDS if args.revision_protocol else 2
    ))
    timesteps = int(args.drl_local_timesteps if args.drl_local_timesteps is not None else (
        REVISION_DRL_LOCAL_TIMESTEPS if args.revision_protocol else 20_000
    ))
    rows: List[Dict[str, Any]] = []
    for mu in args.mus:
        for seed in args.seeds:
            result = run_training_loop(
                mode=str(args.mode),
                min_flows=int(args.min_flows),
                max_clients=int(args.max_clients),
                rounds=rounds,
                seed=int(seed),
                aggregator="fedprox",
                prox_mu=float(mu),
                local_model="drl_dqn",
                cluster_strategy="none",
                drl_augment_target_minority_frac=0.0,
                drl_local_timesteps=timesteps,
                log_round_test_counts=True,
                drl_max_steps_episode=int(args.drl_max_steps_episode),
                drl_eval_episodes=int(args.drl_eval_episodes),
                device=str(args.device),
            )
            summary = result["summary"]
            rows.append(
                {
                    "prox_mu": float(mu),
                    "seed": int(seed),
                    "kappa": summary.get("kappa"),
                    "specificity": _specificity(summary),
                    "report_path": str(result["report_path"]),
                }
            )
    return {
        "rounds": rounds,
        "drl_local_timesteps": timesteps,
        "rows": rows,
        "zero_specificity_by_mu": {
            str(mu): smallest_kappa_at_zero_specificity(
                [row for row in rows if row["prox_mu"] == float(mu)]
            )
            for mu in args.mus
        },
    }


def main() -> int:
    args = parse_args()
    payload: Dict[str, Any] = {
        "cohort": {
            "mode": str(args.mode),
            "max_clients": int(args.max_clients),
            "min_flows": int(args.min_flows),
            "cluster_strategy": "none",
            "drl_augment_target_minority_frac": 0.0,
            "note": (
                "Same entry point as plain FedAvg: realistic_balanced, "
                "no clustering, no augmentation. The supervised mu sweep "
                "is not this run."
            ),
        },
        "seeds": [int(seed) for seed in args.seeds],
        "mus": [float(mu) for mu in args.mus],
        "reference_mu": 0.0,
        "executed": bool(args.execute),
    }
    if args.execute:
        payload["training"] = execute_sweep(args)
    tag = f"_{args.tag}" if str(args.tag) else ""
    out = _PROJECT_ROOT / "reports" / "baselines" / f"revision_fedprox_drl_schedule{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[fedprox] wrote {out.relative_to(_PROJECT_ROOT)}")
    print(f"[fedprox] mus={payload['mus']} seeds={payload['seeds']} executed={payload['executed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
