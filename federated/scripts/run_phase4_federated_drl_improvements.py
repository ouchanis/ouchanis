"""Phase 4 federated DRL improvement sweep across DQN, PPO and A2C.

Verifies the May-2026 federated DRL improvement pass:

- Per-algorithm hyperparameter tuning (soft target updates / entropy bonus /
  n_steps bump) — see
  :mod:`federated.client.local_drl_fedavg`.
- Optional **personalized FL+RL evaluation**: each client briefly fine-tunes
  the FedAvg policy on its own train split before metrics are computed — see
  :func:`federated.drl_gateway.evaluate.evaluate_sb3_fedavg_policy_on_clients`.

Quick smoke (CPU, default 8 clients, 2 rounds, 4k local timesteps, no
personalization fine-tune):

    python federated/scripts/run_phase4_federated_drl_improvements.py \
        --algos drl_dqn drl_ppo drl_a2c \
        --rounds 2 --local-timesteps 4000 \
        --personalize-timesteps 0 \
        --drl-eval-episodes 4

Full federated sweep (GPU, default rounds/timesteps from CLI):

    python federated/scripts/run_phase4_federated_drl_improvements.py \
        --rounds 3 --local-timesteps 30000 --personalize-timesteps 0 3000

Each run writes its own HFL JSON under ``federated/reports/``; a combined
summary lands at ``reports/phase4/federated_drl_improvements_summary.{json,md}``.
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
from federated.drl_gateway.fl_dqn_defaults import default_fl_reward_config  # noqa: E402
from federated.orchestration.hfl_simulation import run_training_loop  # noqa: E402
from federated.scripts.run_hfl_training import resolve_device  # noqa: E402

SUMMARY_DIR = PROJECT_ROOT / "reports" / "phase4"
SUMMARY_JSON = SUMMARY_DIR / "federated_drl_improvements_summary.json"
SUMMARY_MD = SUMMARY_DIR / "federated_drl_improvements_summary.md"

REWARD_GRID: Dict[str, GatewayRewardConfig] = {
    "default_fn_heavy": default_fl_reward_config(),
    "symmetric": GatewayRewardConfig(
        correct_reward=1.0,
        false_positive_penalty=2.0,
        false_negative_penalty=2.0,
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


def _non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"expected integer, got {value!r}") from e
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return parsed


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 4 federated DRL improvements sweep (DQN/PPO/A2C).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--algos",
        nargs="+",
        default=["drl_dqn", "drl_ppo", "drl_a2c"],
        choices=["drl_dqn", "drl_ppo", "drl_a2c"],
        help="Local-model tags to sweep.",
    )
    p.add_argument(
        "--reward-grid",
        nargs="+",
        default=["default_fn_heavy"],
        choices=sorted(REWARD_GRID),
    )
    p.add_argument("--rounds", type=_positive_int, default=3)
    p.add_argument("--local-timesteps", type=_positive_int, default=30_000)
    p.add_argument(
        "--personalize-timesteps",
        nargs="+",
        type=_non_negative_int,
        default=[3000],
        help="Personalized fine-tune budget per client at eval time. "
        "Set to 0 to disable personalization (policy FedAvg-only). Pass "
        "multiple values to compare on the same training run, e.g. "
        "`--personalize-timesteps 0 3000` for the ablation.",
    )
    p.add_argument(
        "--cluster-strategies",
        nargs="+",
        default=["profile"],
        choices=["none", "profile"],
        help="Profile clustering settings to sweep. 'profile' keeps a "
        "separate averaged policy per (benign_only, malicious_only, mixed) "
        "cluster — the FL+RL analogue of the supervised cluster-FL pass "
        "that broke the federated macro-F1 ceiling. Default is `profile` "
        "(the headline win); pass `--cluster-strategies none profile` to "
        "ablate against vanilla FedAvg.",
    )
    p.add_argument(
        "--mode",
        default="realistic",
        choices=["controlled", "semi_controlled", "realistic"],
    )
    p.add_argument(
        "--availability-profile",
        choices=["none", "iot_realistic"],
        default="none",
    )
    p.add_argument("--min-active-clients", type=int, default=None)
    p.add_argument("--max-clients", type=int, default=8)
    p.add_argument("--min-flows", type=int, default=300)
    p.add_argument("--n-fogs", type=int, default=1)
    p.add_argument("--drl-window-size", type=int, default=10)
    p.add_argument("--drl-max-steps-episode", type=int, default=2000)
    p.add_argument("--drl-eval-episodes", type=int, default=8)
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
    # Deduplicate while preserving order so 0 always runs first.
    seen: set[int] = set()
    args.personalize_timesteps = [
        v for v in args.personalize_timesteps if not (v in seen or seen.add(v))
    ]
    return args


def _row_from_summary(
    *,
    algo_tag: str,
    reward_name: str,
    reward_config: GatewayRewardConfig,
    personalize_ts: int,
    cluster_strategy: str,
    result: Dict[str, object],
    elapsed: float,
) -> Dict[str, object]:
    summary = result["summary"]
    test_summary = summary["final_global_test_summary"]
    best_local = (
        (summary.get("drl_policy_baselines") or {}).get("best_last_local_policy")
        or {}
    )
    return {
        "algo": str(summary.get("drl_sb3_algo") or algo_tag.upper()),
        "local_model": str(algo_tag),
        "reward_name": reward_name,
        "reward_config": asdict(reward_config),
        "personalize_timesteps": int(personalize_ts),
        "policy_scope": "personalized" if int(personalize_ts) > 0 else "fedavg",
        "cluster_strategy": str(cluster_strategy),
        "rounds": int(summary["rounds"]),
        "local_timesteps": int(summary["drl_local_timesteps"]),
        "mode": str(summary["experiment_mode"]),
        "n_selected_clients": int(summary["n_selected_clients"]),
        "fedavg_macro_test_accuracy": float(test_summary["macro_test_accuracy"]),
        "fedavg_macro_test_precision": float(test_summary.get("macro_test_precision", 0.0)),
        "fedavg_macro_test_recall": float(test_summary.get("macro_test_recall", 0.0)),
        "fedavg_macro_test_f1": float(test_summary["macro_test_f1"]),
        "fedavg_macro_test_fpr": float(test_summary.get("macro_test_fpr", 0.0)),
        "fedavg_macro_test_fnr": float(test_summary.get("macro_test_fnr", 0.0)),
        "fedavg_macro_test_balanced_accuracy": float(
            test_summary.get("macro_test_balanced_accuracy", 0.0)
        ),
        "fedavg_weighted_test_accuracy": float(test_summary["weighted_test_accuracy"]),
        "fedavg_weighted_test_precision": float(
            test_summary.get("weighted_test_precision", 0.0)
        ),
        "fedavg_weighted_test_recall": float(test_summary.get("weighted_test_recall", 0.0)),
        "fedavg_weighted_test_f1": float(test_summary["weighted_test_f1"]),
        "fedavg_weighted_test_fpr": float(test_summary.get("weighted_test_fpr", 0.0)),
        "fedavg_weighted_test_fnr": float(test_summary.get("weighted_test_fnr", 0.0)),
        "fedavg_micro_test_accuracy": float(test_summary.get("micro_test_accuracy", 0.0)),
        "fedavg_micro_test_precision": float(test_summary.get("micro_test_precision", 0.0)),
        "fedavg_micro_test_recall": float(test_summary.get("micro_test_recall", 0.0)),
        "fedavg_micro_test_f1": float(test_summary.get("micro_test_f1", 0.0)),
        "fedavg_micro_test_fpr": float(test_summary.get("micro_test_fpr", 0.0)),
        "fedavg_micro_test_fnr": float(test_summary.get("micro_test_fnr", 0.0)),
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
        "fedavg_macro_mean_observe_before_decision": float(
            test_summary.get("macro_mean_observe_before_decision", 0.0)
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
        "best_local_macro_test_fpr": (
            float(best_local["macro_test_fpr"])
            if "macro_test_fpr" in best_local
            else None
        ),
        "report_path": str(result["report_path"]),
        "elapsed_seconds": round(elapsed, 3),
    }


def _run_combo(
    *,
    algo_tag: str,
    reward_name: str,
    reward_config: GatewayRewardConfig,
    personalize_ts: int,
    cluster_strategy: str,
    common: Dict[str, object],
) -> Dict[str, object]:
    started = time.time()
    result = run_training_loop(
        local_model=algo_tag,
        aggregator="fedavg",
        prox_mu=0.0,
        drl_reward_config=reward_config,
        drl_personalize_finetune_timesteps=int(personalize_ts),
        cluster_strategy=str(cluster_strategy),
        **common,
    )
    elapsed = time.time() - started
    return _row_from_summary(
        algo_tag=algo_tag,
        reward_name=reward_name,
        reward_config=reward_config,
        personalize_ts=personalize_ts,
        cluster_strategy=cluster_strategy,
        result=result,
        elapsed=elapsed,
    )


def _print_table(rows: List[Dict[str, object]]) -> None:
    if not rows:
        print("\nNo successful runs to summarize.\n")
        return
    print()
    print("=" * 150)
    print("Phase 4 - federated DRL improvements")
    print("=" * 150)
    header = (
        f"{'Algo':<5} {'Reward':<18} {'Scope':<12} {'Cluster':<8} {'Personal':>8} "
        f"{'Rounds':>6} {'Steps':>8} {'F1':>7} {'Prec':>7} {'Rec':>7} "
        f"{'FPR':>7} {'FNR':>7} {'MicBal':>7} {'Best F1':>8}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        best = row["best_local_macro_test_f1"]
        best_s = "n/a" if best is None else f"{float(best):.4f}"
        print(
            f"{str(row['algo']):<5} "
            f"{str(row['reward_name']):<18} "
            f"{str(row['policy_scope']):<12} "
            f"{str(row['cluster_strategy']):<8} "
            f"{int(row['personalize_timesteps']):>8} "
            f"{int(row['rounds']):>6} "
            f"{int(row['local_timesteps']):>8} "
            f"{float(row['fedavg_macro_test_f1']):>7.4f} "
            f"{float(row['fedavg_macro_test_precision']):>7.4f} "
            f"{float(row['fedavg_macro_test_recall']):>7.4f} "
            f"{float(row['fedavg_macro_test_fpr']):>7.4f} "
            f"{float(row['fedavg_macro_test_fnr']):>7.4f} "
            f"{float(row['fedavg_micro_test_balanced_accuracy']):>7.4f} "
            f"{best_s:>8}"
        )
    print()


def _write_markdown(
    rows: List[Dict[str, object]], args: argparse.Namespace
) -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        "# Phase 4 - Federated DRL improvements",
        "",
        "Federated DRL improvement sweep across DQN / PPO / A2C with the "
        "May-2026 hyperparameter pass, personalized FL+RL evaluation hook, "
        "and optional **profile-cluster FedAvg** (the "
        "FL+RL analogue of the supervised cluster-FL pass that broke the "
        "0.75 macro-F1 ceiling).",
        "",
        f"- Mode: `{args.mode}`",
        f"- Availability profile: `{args.availability_profile}`",
        f"- Algos: `{', '.join(args.algos)}`",
        f"- Reward grid: `{', '.join(args.reward_grid)}`",
        f"- Cluster strategies: `{', '.join(args.cluster_strategies)}`",
        f"- Rounds: `{args.rounds}`",
        f"- Local timesteps per client per round: `{args.local_timesteps}`",
        f"- Personalize fine-tune budgets: `{', '.join(str(x) for x in args.personalize_timesteps)}`",
        f"- Eval episodes: `{args.drl_eval_episodes}`",
        "",
        "## Results",
        "",
        "| Algo | Reward | Scope | Cluster | Personalize TS | Rounds | Steps | "
        "Macro F1 | Precision | Recall | FPR | FNR | Micro Bal. Acc | Weighted F1 | "
        "TP | TN | FP | FN | Observe Rate | Mean Reward | Best Local Macro F1 | Report |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        best_f1 = r["best_local_macro_test_f1"]
        best_f1_s = "" if best_f1 is None else f"{float(best_f1):.4f}"
        lines.append(
            f"| {r['algo']} | {r['reward_name']} | "
            f"{r['policy_scope']} | "
            f"{r['cluster_strategy']} | "
            f"{int(r['personalize_timesteps'])} | "
            f"{int(r['rounds'])} | "
            f"{int(r['local_timesteps'])} | "
            f"{float(r['fedavg_macro_test_f1']):.4f} | "
            f"{float(r['fedavg_macro_test_precision']):.4f} | "
            f"{float(r['fedavg_macro_test_recall']):.4f} | "
            f"{float(r['fedavg_macro_test_fpr']):.4f} | "
            f"{float(r['fedavg_macro_test_fnr']):.4f} | "
            f"{float(r['fedavg_micro_test_balanced_accuracy']):.4f} | "
            f"{float(r['fedavg_weighted_test_f1']):.4f} | "
            f"{int(r['fedavg_total_tp'])} | "
            f"{int(r['fedavg_total_tn'])} | "
            f"{int(r['fedavg_total_fp'])} | "
            f"{int(r['fedavg_total_fn'])} | "
            f"{float(r['fedavg_macro_observe_action_rate']):.4f} | "
            f"{float(r['fedavg_macro_mean_episode_reward']):.2f} | "
            f"{best_f1_s} | `{r['report_path']}` |"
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
        rounds=int(args.rounds),
        drl_local_timesteps=int(args.local_timesteps),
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

    for algo_tag in args.algos:
        for reward_name in args.reward_grid:
            reward_config = REWARD_GRID[reward_name]
            for cluster_strategy in args.cluster_strategies:
                for personalize_ts in args.personalize_timesteps:
                    label = (
                        f"{algo_tag} | reward={reward_name} | "
                        f"cluster={cluster_strategy} | personalize_ts={personalize_ts}"
                    )
                    print(f"\n>>> Running {label} ...", flush=True)
                    try:
                        row = _run_combo(
                            algo_tag=algo_tag,
                            reward_name=reward_name,
                            reward_config=reward_config,
                            personalize_ts=int(personalize_ts),
                            cluster_strategy=str(cluster_strategy),
                            common=common,
                        )
                        rows.append(row)
                        best_s = (
                            "n/a"
                            if row["best_local_macro_test_f1"] is None
                            else f"{float(row['best_local_macro_test_f1']):.4f}"
                        )
                        print(
                            f"    FedAvg macro F1 = {row['fedavg_macro_test_f1']:.4f}  "
                            f"best local macro F1 = {best_s}  "
                            f"({row['elapsed_seconds']:.1f}s)",
                            flush=True,
                        )
                    except Exception as exc:  # noqa: BLE001
                        print(f"    FAILED: {exc}", file=sys.stderr)
                        failures.append(
                            {
                                "algo": algo_tag,
                                "reward_name": reward_name,
                                "cluster_strategy": str(cluster_strategy),
                                "personalize_timesteps": int(personalize_ts),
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
