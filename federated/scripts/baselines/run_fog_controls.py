"""Fog-pooled detector and the no-copy multi-fog arm.

The pooled arm concatenates each fog's own training rows and trains one
detector on that pool. The hierarchical arm uses at least two fogs, the
M1 cohort, profile clustering, and no augmentation, so the only values
that cross from fog to cloud are parameter vectors. M3, if run at all,
stays inside its fog and is labeled pooling.

Without ``--execute`` this writes the assignment and the row counts.

    python federated/scripts/baselines/run_fog_controls.py
    python federated/scripts/baselines/run_fog_controls.py --execute --revision-protocol
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from federated.client.partition import load_clean_dataframe, partition_by_src_ip
from federated.fog_control import (
    aggregate_claims,
    hierarchical_claim,
    pooled_frame,
    require_disjoint_fogs,
    specificity_gap,
)
from federated.orchestration.hfl_simulation import select_useful_clients
from federated.revision_protocol import REVISION_SEEDS

# Same ratio the M1 selector uses. This script does not sweep it.
ONE_CLASS_TO_MIXED_RATIO = 1.5
OBSERVATION_NOTE = (
    "The pooled detector is trained and scored with one slot. The "
    "federated policy uses one slot per client. Both specificities are "
    "computed on the same held-out rows. The observation vectors differ."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fog-pooled control and multi-fog HFL.")
    parser.add_argument("--mode", default="realistic_balanced")
    parser.add_argument("--max-clients", type=int, default=8)
    parser.add_argument("--min-flows", type=int, default=300)
    parser.add_argument("--n-fogs", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(REVISION_SEEDS))
    parser.add_argument("--revision-protocol", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--drl-local-timesteps", type=int, default=None)
    parser.add_argument("--drl-max-steps-episode", type=int, default=2000)
    parser.add_argument("--drl-eval-episodes", type=int, default=12)
    parser.add_argument("--tag", default="")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def load_selected(args: argparse.Namespace) -> tuple[list[str], Dict[str, Any]]:
    """The M1 cohort. This does not use the shared cohort CLI fields."""
    frame = load_clean_dataframe()
    clients = partition_by_src_ip(frame, min_flows=int(args.min_flows))
    client_ids = select_useful_clients(
        clients,
        max_clients=int(args.max_clients),
        mode=str(args.mode),
        one_class_to_mixed_ratio=ONE_CLASS_TO_MIXED_RATIO,
    )
    selected = {client_id: clients[client_id] for client_id in client_ids}
    return list(client_ids), selected


def build_plan(args: argparse.Namespace) -> Dict[str, Any]:
    client_ids, selected = load_selected(args)
    fog_map = require_disjoint_fogs(client_ids, int(args.n_fogs))
    fogs = []
    for fog_id, members in sorted(fog_map.items()):
        pooled = pooled_frame(selected, members)
        fogs.append(
            {
                "fog_id": int(fog_id),
                "client_ids": list(members),
                "n_rows": int(len(pooled)),
                "label": "intra_fog_pool",
            }
        )
    return {
        "mode": str(args.mode),
        "client_ids": client_ids,
        "n_fogs": int(args.n_fogs),
        "fogs": fogs,
        "pooled_control": {
            "what_moves": (
                "Each fog detector is trained on the concatenation of its "
                "own clients' rows. Those rows are not sent to another fog "
                "or to the cloud."
            ),
        },
        "hierarchical_arm": {
            "n_fogs": int(args.n_fogs),
            "cluster_strategy": "profile",
            "drl_augment_target_minority_frac": 0.0,
            "what_crosses_fog_cloud": "parameter vectors only",
            "note": (
                "M1 is the cohort selection. M2 is profile clustering. "
                "M3 is off. A hierarchical gain is claimed only when the "
                "cloud specificity exceeds the mean of the per-fog pooled "
                "detectors."
            ),
        },
        "m3": {
            "label": "intra_fog_pooling",
            "copies_rows": True,
            "crosses_fog_boundary": False,
        },
    }


def _budget(args: argparse.Namespace) -> tuple[int, int]:
    from federated.revision_protocol import REVISION_DRL_LOCAL_TIMESTEPS, REVISION_FED_ROUNDS

    rounds = int(args.rounds if args.rounds is not None else (
        REVISION_FED_ROUNDS if args.revision_protocol else 2
    ))
    timesteps = int(args.drl_local_timesteps if args.drl_local_timesteps is not None else (
        REVISION_DRL_LOCAL_TIMESTEPS if args.revision_protocol else 20_000
    ))
    return rounds, timesteps


def _train_one_seed(
    args: argparse.Namespace,
    plan: Dict[str, Any],
    selected: Dict[str, Any],
    seed: int,
    rounds: int,
    timesteps: int,
) -> Dict[str, Any]:
    from federated.client.local_drl_fedavg import train_one_client_sb3_fedavg
    from federated.drl_gateway.evaluate import evaluate_sb3_fedavg_policy_on_clients
    from federated.drl_gateway.prep import build_scaled_device_splits, resolve_feature_columns
    from federated.orchestration.hfl_simulation import run_training_loop
    from federated.revision_protocol import pooled_counts

    feature_cols = resolve_feature_columns(selected)
    train, val, _test, meta, _scaler = build_scaled_device_splits(selected, feature_cols)
    per_fog = []
    for fog in plan["fogs"]:
        members = list(fog["client_ids"])
        pooled = pooled_frame(train, members)
        fog_key = f"fog{fog['fog_id']}"
        trained = train_one_client_sb3_fedavg(
            fog_key,
            {fog_key: pooled},
            {fog_key: {"name": fog_key, "attack_prob": 0.5}},
            feature_cols,
            algo="DQN",
            client_slot=0,
            n_client_slots=1,
            initial_policy_state_dict=None,
            device=str(args.device),
            seed=int(seed),
            total_timesteps=timesteps,
            augment_target_minority_frac=0.0,
            max_steps_episode=int(args.drl_max_steps_episode),
        )
        rows = evaluate_sb3_fedavg_policy_on_clients(
            trained["state_dict"],
            device_data_val={cid: val[cid] for cid in members},
            device_meta={cid: meta[cid] for cid in members},
            feature_cols=feature_cols,
            client_ids=members,
            slot_by_client={cid: 0 for cid in members},
            n_slots=1,
            algo_name="DQN",
            device=str(args.device),
            seed=int(seed),
            local_finetune_timesteps=0,
            max_steps_episode=int(args.drl_max_steps_episode),
            n_episodes=int(args.drl_eval_episodes),
        )
        counts = pooled_counts(rows)
        tn = counts["tn"]
        fp = counts["fp"]
        specificity = (tn / (tn + fp)) if (tn + fp) else None
        per_fog.append({"fog_id": fog["fog_id"], "specificity": specificity, "counts": counts})
    cloud = run_training_loop(
        mode=str(args.mode),
        min_flows=int(args.min_flows),
        max_clients=int(args.max_clients),
        one_class_to_mixed_ratio=ONE_CLASS_TO_MIXED_RATIO,
        n_fogs=int(args.n_fogs),
        rounds=rounds,
        seed=int(seed),
        local_model="drl_dqn",
        cluster_strategy="profile",
        drl_augment_target_minority_frac=0.0,
        drl_local_timesteps=timesteps,
        drl_max_steps_episode=int(args.drl_max_steps_episode),
        drl_eval_episodes=int(args.drl_eval_episodes),
        device=str(args.device),
    )
    cloud_spec = (cloud["summary"].get("final_global_test_summary") or {}).get(
        "micro_test_specificity"
    )
    gap = specificity_gap(
        None if cloud_spec is None else float(cloud_spec),
        [row["specificity"] for row in per_fog if row["specificity"] is not None],
    )
    return {
        "seed": int(seed),
        "per_fog": per_fog,
        "cloud_specificity": cloud_spec,
        "gap": gap,
        "hierarchical_claim": hierarchical_claim(None if gap is None else gap["gap"]),
        "cloud_report": str(cloud["report_path"]),
    }


def execute(args: argparse.Namespace, plan: Dict[str, Any]) -> Dict[str, Any]:
    client_ids, selected = load_selected(args)
    if list(client_ids) != list(plan["client_ids"]):
        raise SystemExit("The training cohort does not match the fog plan.")
    rounds, timesteps = _budget(args)
    per_seed = [
        _train_one_seed(args, plan, selected, int(seed), rounds, timesteps)
        for seed in args.seeds
    ]
    return {
        "rounds": rounds,
        "drl_local_timesteps": timesteps,
        "seeds": [int(seed) for seed in args.seeds],
        "per_seed": per_seed,
        "hierarchical_claim": aggregate_claims(
            [row["hierarchical_claim"] for row in per_seed]
        ),
        "observation_note": OBSERVATION_NOTE,
    }


def main() -> int:
    args = parse_args()
    plan = build_plan(args)
    payload: Dict[str, Any] = {"seeds": [int(s) for s in args.seeds], "executed": bool(args.execute), **plan}
    if args.execute:
        payload["training"] = execute(args, plan)
        payload["hierarchical_claim"] = payload["training"]["hierarchical_claim"]
    else:
        payload["hierarchical_claim"] = "unmeasured"
    tag = f"_{args.tag}" if str(args.tag) else ""
    out = _PROJECT_ROOT / "reports" / "baselines" / f"revision_fog_controls{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[fog] wrote {out.relative_to(_PROJECT_ROOT)}")
    for fog in plan["fogs"]:
        print(
            f"[fog] fog={fog['fog_id']} n_rows={fog['n_rows']} clients={fog['client_ids']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
