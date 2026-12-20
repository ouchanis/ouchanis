"""Phase 4 realistic federated DQN sweep.

Runs the improvement grid proposed for the federated DRL path:

- reward: symmetric FP/FN versus stronger false-negative penalty
- rounds: 3 and 5
- local_timesteps: 50k and 100k
- baseline: best last local policy, recorded beside the FedAvg policy

Example:

    python federated/scripts/run_phase4_federated_dqn_sweep.py --device cpu

For a faster smoke run:

    python federated/scripts/run_phase4_federated_dqn_sweep.py \
        --rounds-grid 3 --timesteps-grid 5000 --drl-eval-episodes 3
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated.drl_gateway.env import GatewayRewardConfig  # noqa: E402
from federated.orchestration.hfl_simulation import run_training_loop  # noqa: E402
from federated.scripts.run_hfl_training import resolve_device  # noqa: E402

SUMMARY_DIR = PROJECT_ROOT / "reports" / "phase4"
SUMMARY_JSON = SUMMARY_DIR / "federated_dqn_sweep_summary.json"
SUMMARY_MD = SUMMARY_DIR / "federated_dqn_sweep_summary.md"

REWARD_GRID: Dict[str, GatewayRewardConfig] = {
    "symmetric": GatewayRewardConfig(
        correct_reward=1.0,
        false_positive_penalty=2.0,
        false_negative_penalty=2.0,
        observe_cost=0.1,
    ),
    "fn_heavy": GatewayRewardConfig(
        correct_reward=1.0,
        false_positive_penalty=2.0,
        false_negative_penalty=4.0,
        observe_cost=0.1,
    ),
}


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected integer, got {value!r}") from e
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return parsed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run realistic federated DQN reward/budget sweep.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--reward-grid",
        nargs="+",
        default=["symmetric", "fn_heavy"],
        choices=sorted(REWARD_GRID),
    )
    p.add_argument("--rounds-grid", nargs="+", type=_positive_int, default=[3, 5])
    p.add_argument(
        "--timesteps-grid",
        nargs="+",
        type=_positive_int,
        default=[50_000, 100_000],
    )
    p.add_argument(
        "--mode",
        default="realistic",
        choices=["controlled", "semi_controlled", "realistic"],
    )
    p.add_argument("--availability-profile", choices=["none", "iot_realistic"], default="none")
    p.add_argument("--min-active-clients", type=int, default=None)
    p.add_argument("--max-clients", type=int, default=8)
    p.add_argument("--min-flows", type=int, default=300)
    p.add_argument("--n-fogs", type=int, default=1)
    p.add_argument("--drl-window-size", type=int, default=10)
    p.add_argument("--drl-max-steps-episode", type=int, default=2000)
    p.add_argument("--drl-eval-episodes", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--skip-best-local-baseline",
        action="store_true",
        help="Do not evaluate the best last local policy baseline.",
    )
    args = p.parse_args()
    if args.min_active_clients is not None and args.min_active_clients < 1:
        raise SystemExit("ERROR: --min-active-clients must be >= 1.")
    return args


def _run_one(
    *,
    reward_name: str,
    reward_config: GatewayRewardConfig,
    rounds: int,
    local_timesteps: int,
    common: Dict[str, object],
) -> Dict[str, object]:
    started = time.time()
    result = run_training_loop(
        local_model="drl_dqn",
        aggregator="fedavg",
        prox_mu=0.0,
        rounds=int(rounds),
        drl_local_timesteps=int(local_timesteps),
        drl_reward_config=reward_config,
        **common,
    )
    elapsed = time.time() - started
    summary = result["summary"]
    test_summary = summary["final_global_test_summary"]
    best_local = (
        (summary.get("drl_policy_baselines") or {}).get("best_last_local_policy")
        or {}
    )
    return {
        "reward_name": reward_name,
        "reward_config": asdict(reward_config),
        "rounds": int(summary["rounds"]),
        "local_timesteps": int(summary["drl_local_timesteps"]),
        "mode": str(summary["experiment_mode"]),
        "availability_profile": str(summary["availability_profile"]),
        "n_selected_clients": int(summary["n_selected_clients"]),
        "fedavg_macro_test_accuracy": float(test_summary["macro_test_accuracy"]),
        "fedavg_macro_test_precision": float(test_summary.get("macro_test_precision", 0.0)),
        "fedavg_macro_test_recall": float(test_summary.get("macro_test_recall", 0.0)),
        "fedavg_macro_test_f1": float(test_summary["macro_test_f1"]),
        "fedavg_macro_test_specificity": float(
            test_summary.get("macro_test_specificity", 0.0)
        ),
        "fedavg_macro_test_fpr": float(test_summary.get("macro_test_fpr", 0.0)),
        "fedavg_macro_test_fnr": float(test_summary.get("macro_test_fnr", 0.0)),
        "fedavg_macro_test_balanced_accuracy": float(
            test_summary.get("macro_test_balanced_accuracy", 0.0)
        ),
        "fedavg_macro_test_mcc": float(test_summary.get("macro_test_mcc", 0.0)),
        "fedavg_weighted_test_accuracy": float(test_summary["weighted_test_accuracy"]),
        "fedavg_weighted_test_precision": float(
            test_summary.get("weighted_test_precision", 0.0)
        ),
        "fedavg_weighted_test_recall": float(test_summary.get("weighted_test_recall", 0.0)),
        "fedavg_weighted_test_f1": float(test_summary["weighted_test_f1"]),
        "fedavg_micro_test_f1": float(test_summary.get("micro_test_f1", 0.0)),
        "fedavg_micro_test_balanced_accuracy": float(
            test_summary.get("micro_test_balanced_accuracy", 0.0)
        ),
        "fedavg_total_tp": int(test_summary.get("total_tp", 0)),
        "fedavg_total_tn": int(test_summary.get("total_tn", 0)),
        "fedavg_total_fp": int(test_summary.get("total_fp", 0)),
        "fedavg_total_fn": int(test_summary.get("total_fn", 0)),
        "fedavg_macro_observe_action_rate": float(
            test_summary.get("macro_observe_action_rate", 0.0)
        ),
        "fedavg_macro_mean_episode_reward": float(
            test_summary.get("macro_mean_episode_reward", 0.0)
        ),
        "best_local_policy_client_id": best_local.get("policy_client_id"),
        "best_local_macro_test_f1": (
            float(best_local["macro_test_f1"])
            if "macro_test_f1" in best_local
            else None
        ),
        "best_local_weighted_test_f1": (
            float(best_local["weighted_test_f1"])
            if "weighted_test_f1" in best_local
            else None
        ),
        "report_path": str(result["report_path"]),
        "elapsed_seconds": round(elapsed, 3),
    }


def _print_table(rows: List[Dict[str, object]]) -> None:
    print()
    print("=" * 104)
    print("Phase 4 - federated DQN sweep")
    print("=" * 104)
    header = (
        f"{'Reward':<10} {'Rounds':>6} {'Steps':>10} "
        f"{'F1':>7} {'Prec':>7} {'Rec':>7} {'FPR':>7} "
        f"{'FNR':>7} {'MCC':>7} {'Best F1':>8} {'Report':<24}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        best = row["best_local_macro_test_f1"]
        best_s = "n/a" if best is None else f"{float(best):.4f}"
        print(
            f"{str(row['reward_name']):<10} "
            f"{int(row['rounds']):>6} "
            f"{int(row['local_timesteps']):>10} "
            f"{float(row['fedavg_macro_test_f1']):>7.4f} "
            f"{float(row['fedavg_macro_test_precision']):>7.4f} "
            f"{float(row['fedavg_macro_test_recall']):>7.4f} "
            f"{float(row['fedavg_macro_test_fpr']):>7.4f} "
            f"{float(row['fedavg_macro_test_fnr']):>7.4f} "
            f"{float(row['fedavg_macro_test_mcc']):>7.4f} "
            f"{best_s:>8} "
            f"{Path(str(row['report_path'])).name:<24}"
        )
    print()


def _write_markdown(rows: List[Dict[str, object]], args: argparse.Namespace) -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        "# Phase 4 - Federated DQN sweep",
        "",
        "Realistic federated DQN comparison of FedAvg policy averaging against "
        "the best final local policy baseline.",
        "",
        f"- Mode: `{args.mode}`",
        f"- Availability profile: `{args.availability_profile}`",
        f"- Reward grid: `{', '.join(args.reward_grid)}`",
        f"- Rounds grid: `{', '.join(str(x) for x in args.rounds_grid)}`",
        f"- Local timesteps grid: `{', '.join(str(x) for x in args.timesteps_grid)}`",
        f"- Eval episodes: `{args.drl_eval_episodes}`",
        "",
        "## Results",
        "",
        "| Reward | Rounds | Local timesteps | FedAvg Macro F1 | "
        "Macro Precision | Macro Recall | FPR | FNR | Bal. Acc | MCC | "
        "Weighted F1 | TP | TN | FP | FN | Observe Rate | Mean Reward | "
        "Best Local Macro F1 | Best Local Client | Report |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        best_f1 = r["best_local_macro_test_f1"]
        best_f1_s = "" if best_f1 is None else f"{float(best_f1):.4f}"
        lines.append(
            f"| {r['reward_name']} | {int(r['rounds'])} | "
            f"{int(r['local_timesteps'])} | "
            f"{float(r['fedavg_macro_test_f1']):.4f} | "
            f"{float(r['fedavg_macro_test_precision']):.4f} | "
            f"{float(r['fedavg_macro_test_recall']):.4f} | "
            f"{float(r['fedavg_macro_test_fpr']):.4f} | "
            f"{float(r['fedavg_macro_test_fnr']):.4f} | "
            f"{float(r['fedavg_macro_test_balanced_accuracy']):.4f} | "
            f"{float(r['fedavg_macro_test_mcc']):.4f} | "
            f"{float(r['fedavg_weighted_test_f1']):.4f} | "
            f"{int(r['fedavg_total_tp'])} | "
            f"{int(r['fedavg_total_tn'])} | "
            f"{int(r['fedavg_total_fp'])} | "
            f"{int(r['fedavg_total_fn'])} | "
            f"{float(r['fedavg_macro_observe_action_rate']):.4f} | "
            f"{float(r['fedavg_macro_mean_episode_reward']):.2f} | "
            f"{best_f1_s} | {r['best_local_policy_client_id'] or ''} | "
            f"`{r['report_path']}` |"
        )
    lines.append("")
    SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    resolved_device = resolve_device(args.device)

    common: Dict[str, object] = dict(
        min_flows=int(args.min_flows),
        n_fogs=int(args.n_fogs),
        max_clients=int(args.max_clients),
        local_epochs=1,
        learning_rate=1e-4,
        batch_size=128,
        device=resolved_device,
        mode=str(args.mode),
        seed=int(args.seed),
        availability_profile=str(args.availability_profile),
        min_active_clients=args.min_active_clients,
        drl_window_size=int(args.drl_window_size),
        drl_max_steps_episode=int(args.drl_max_steps_episode),
        drl_eval_episodes=int(args.drl_eval_episodes),
        drl_best_local_baseline=not args.skip_best_local_baseline,
    )

    rows: List[Dict[str, object]] = []
    failures: List[Dict[str, object]] = []

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

    def _persist(*, partial: bool) -> None:
        """Snapshot the current results to disk.

        Called after every grid cell with ``partial=True`` so a killed Kaggle
        kernel still leaves the completed rows on disk. Final call is
        ``partial=False`` to mark the run complete.
        """
        payload = {
            "args": vars(args),
            "device": resolved_device,
            "partial": bool(partial),
            "n_rows_so_far": len(rows),
            "rows": rows,
            "failures": failures,
        }
        SUMMARY_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _write_markdown(rows, args)

    for reward_name in args.reward_grid:
        reward_config = REWARD_GRID[reward_name]
        for rounds in args.rounds_grid:
            for timesteps in args.timesteps_grid:
                label = f"{reward_name} | rounds={rounds} | local_timesteps={timesteps}"
                print(f"\n>>> Running {label} ...", flush=True)
                try:
                    row = _run_one(
                        reward_name=reward_name,
                        reward_config=reward_config,
                        rounds=int(rounds),
                        local_timesteps=int(timesteps),
                        common=common,
                    )
                    rows.append(row)
                    print(
                        f"    FedAvg macro F1 = {row['fedavg_macro_test_f1']:.4f}  "
                        f"best local macro F1 = {row['best_local_macro_test_f1']}  "
                        f"({row['elapsed_seconds']:.1f}s)",
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"    FAILED: {exc}", file=sys.stderr)
                    failures.append(
                        {
                            "reward_name": reward_name,
                            "rounds": int(rounds),
                            "local_timesteps": int(timesteps),
                            "error": repr(exc),
                        }
                    )
                _persist(partial=True)

    _print_table(rows)
    _persist(partial=False)

    print(f"[phase4] wrote {SUMMARY_JSON.relative_to(PROJECT_ROOT)}")
    print(f"[phase4] wrote {SUMMARY_MD.relative_to(PROJECT_ROOT)}")

    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
