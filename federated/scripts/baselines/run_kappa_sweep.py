"""Sweep kappa on one frozen client pool.

The pool is selected once, with the original labels. Each level collapses
one more mixed client to its majority class and reruns the same client
ids. Two arms are recorded: plain FedAvg, and profile clustering with
within-fog augmentation. Dirichlet concentration is not a level of this
sweep.

Without ``--execute`` the script only writes the kappa schedule. Training
is the revision protocol when ``--revision-protocol`` is set, and it is
not started by default.

    python federated/scripts/baselines/run_kappa_sweep.py
    python federated/scripts/baselines/run_kappa_sweep.py --execute --revision-protocol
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

from federated.client.partition import load_clean_dataframe, partition_by_src_ip
from federated.orchestration.hfl_simulation import select_useful_clients
from federated.revision_protocol import REVISION_SEEDS
from federated.skew import collapse_schedule, smallest_kappa_at_zero_specificity

ARM_NAMES: tuple[str, ...] = ("plain_fedavg", "cluster_and_within_fog_augmentation")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fixed-pool kappa sweep.")
    parser.add_argument("--mode", default="realistic")
    parser.add_argument("--max-clients", type=int, default=8)
    parser.add_argument("--min-flows", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(REVISION_SEEDS))
    parser.add_argument("--revision-protocol", action="store_true")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Train both arms. Omit this to write only the kappa schedule.",
    )
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--drl-local-timesteps", type=int, default=None)
    parser.add_argument("--drl-max-steps-episode", type=int, default=2000)
    parser.add_argument("--drl-eval-episodes", type=int, default=12)
    parser.add_argument("--tag", default="")
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--levels",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Train only these level indices of the schedule (0 = no client "
            "collapsed). Default: every level. Lets one process run one cell."
        ),
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        default=None,
        choices=list(ARM_NAMES),
        help="Train only these arms. Default: both.",
    )
    return parser.parse_args()


def fixed_pool(args: argparse.Namespace) -> Dict[str, Any]:
    frame = load_clean_dataframe()
    clients = partition_by_src_ip(frame, min_flows=int(args.min_flows))
    # The ratio is passed only because the selector requires it. This sweep
    # does not loop over it. The realistic pool does not use the cap.
    client_ids = select_useful_clients(
        clients,
        max_clients=int(args.max_clients),
        mode=str(args.mode),
        one_class_to_mixed_ratio=1.5,
    )
    selected = {client_id: clients[client_id] for client_id in client_ids}
    levels = collapse_schedule(selected)
    return {
        "mode": str(args.mode),
        "max_clients": int(args.max_clients),
        "min_flows": int(args.min_flows),
        "client_ids": client_ids,
        "levels": levels,
        "note": (
            "Client ids are selected once on the original labels. "
            "kappa rises only by collapsing mixed clients to their majority "
            "label. The M1 cap is not a sweep axis. Dirichlet concentration "
            "is not this threshold."
        ),
        "arms": [
            {
                "name": "plain_fedavg",
                "cluster_strategy": "none",
                "drl_augment_target_minority_frac": 0.0,
            },
            {
                "name": "cluster_and_within_fog_augmentation",
                "cluster_strategy": "profile",
                "drl_augment_target_minority_frac": 0.4,
                "drl_augment_pool_scope": "fog",
            },
        ],
    }


def _specificity(summary: Dict[str, Any]) -> float | None:
    test_summary = (summary or {}).get("final_global_test_summary") or {}
    value = test_summary.get("micro_test_specificity")
    if value is None:
        return None
    return float(value)


def execute_sweep(args: argparse.Namespace, pool: Dict[str, Any]) -> Dict[str, Any]:
    from federated.orchestration.hfl_simulation import run_training_loop
    from federated.revision_protocol import (
        REVISION_DRL_LOCAL_TIMESTEPS,
        REVISION_FED_ROUNDS,
    )

    rounds = int(args.rounds if args.rounds is not None else (
        REVISION_FED_ROUNDS if args.revision_protocol else 2
    ))
    timesteps = int(args.drl_local_timesteps if args.drl_local_timesteps is not None else (
        REVISION_DRL_LOCAL_TIMESTEPS if args.revision_protocol else 20_000
    ))
    rows: List[Dict[str, Any]] = []
    level_ids = set(range(len(pool["levels"]))) if args.levels is None else set(args.levels)
    unknown = sorted(level_ids - set(range(len(pool["levels"]))))
    if unknown:
        raise SystemExit(
            f"--levels {unknown} out of range: the schedule has {len(pool['levels'])} levels."
        )
    arm_names = set(ARM_NAMES) if args.arms is None else set(args.arms)
    for level_idx, level in enumerate(pool["levels"]):
        if level_idx not in level_ids:
            continue
        for arm in pool["arms"]:
            if arm["name"] not in arm_names:
                continue
            for seed in args.seeds:
                result = run_training_loop(
                    mode=str(args.mode),
                    min_flows=int(args.min_flows),
                    max_clients=int(args.max_clients),
                    rounds=rounds,
                    seed=int(seed),
                    local_model="drl_dqn",
                    cluster_strategy=str(arm["cluster_strategy"]),
                    drl_local_timesteps=timesteps,
                    drl_augment_target_minority_frac=float(arm["drl_augment_target_minority_frac"]),
                    drl_augment_pool_scope=str(arm.get("drl_augment_pool_scope", "fog")),
                    collapse_client_ids=list(level["collapsed_client_ids"]),
                    log_round_test_counts=arm["name"] == "plain_fedavg",
                    log_state_dependence=bool(args.revision_protocol),
                    drl_max_steps_episode=int(args.drl_max_steps_episode),
                    drl_eval_episodes=int(args.drl_eval_episodes),
                    device=str(args.device),
                )
                summary = result["summary"]
                rows.append(
                    {
                        "arm": arm["name"],
                        "level": int(level_idx),
                        "seed": int(seed),
                        "kappa": summary.get("kappa"),
                        "specificity": _specificity(summary),
                        "collapsed_client_ids": list(level["collapsed_client_ids"]),
                        "report_path": str(result["report_path"]),
                    }
                )
    by_arm = {}
    for arm in pool["arms"]:
        if arm["name"] not in arm_names:
            continue
        arm_rows = [row for row in rows if row["arm"] == arm["name"]]
        by_arm[arm["name"]] = smallest_kappa_at_zero_specificity(arm_rows)
    return {
        "rounds": rounds,
        "drl_local_timesteps": timesteps,
        "levels_trained": sorted(level_ids),
        "arms_trained": sorted(arm_names),
        "rows": rows,
        "thresholds": by_arm,
    }


def main() -> int:
    args = parse_args()
    pool = fixed_pool(args)
    payload: Dict[str, Any] = {
        "seeds": [int(seed) for seed in args.seeds],
        "executed": bool(args.execute),
        "pool": {
            key: value for key, value in pool.items() if key != "levels"
        },
        "levels": pool["levels"],
    }
    if args.execute:
        payload["training"] = execute_sweep(args, pool)
    tag = f"_{args.tag}" if str(args.tag) else ""
    out = _PROJECT_ROOT / "reports" / "baselines" / f"revision_kappa_schedule{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[kappa] wrote {out.relative_to(_PROJECT_ROOT)}")
    for level in pool["levels"]:
        print(
            f"[kappa] collapsed={level['n_collapsed']} "
            f"kappa={level['kappa']:.6f} ids={level['collapsed_client_ids']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
