"""Run the thesis baseline matrix from the baseline-table screenshot.

This script fills the rows that are easy to miss when results are scattered:

- HFL without DRL: supervised MLP FedAvg.
- Federated sequence trainers: LSTM and GRU FedAvg.
- Local-only DQN: best final local policy from the federated DQN run.
- FedAvg + DQN: vanilla shared-policy FedAvg.
- Final HFL + DQN: profile-clustered policy FedAvg, optionally personalized.

Example GPU run:

    python federated/scripts/run_thesis_baseline_matrix.py --device auto

Fast smoke run:

    python federated/scripts/run_thesis_baseline_matrix.py \
        --device cpu --rounds-supervised 1 --rounds-drl 1 \
        --drl-local-timesteps 1000 --drl-eval-episodes 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated.orchestration.hfl_simulation import run_training_loop  # noqa: E402
from federated.scripts.run_hfl_training import resolve_device  # noqa: E402

SUMMARY_DIR = PROJECT_ROOT / "reports" / "phase4"
SUMMARY_JSON = SUMMARY_DIR / "thesis_baseline_matrix_summary.json"
SUMMARY_MD = SUMMARY_DIR / "thesis_baseline_matrix_summary.md"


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
        description="Run thesis baseline matrix with rich metrics.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--mode",
        default="realistic",
        choices=["controlled", "semi_controlled", "realistic"],
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--max-clients", type=_positive_int, default=8)
    p.add_argument("--n-fogs", type=_positive_int, default=1)
    p.add_argument("--min-flows", type=_positive_int, default=300)
    p.add_argument("--local-epochs", type=_positive_int, default=2)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--batch-size", type=_positive_int, default=128)
    p.add_argument(
        "--rounds-supervised",
        type=_positive_int,
        default=5,
        help="FL rounds for MLP / LSTM / GRU rows. Lower this to 2-3 for a fast "
        "Kaggle iteration; the personalized-head ablation finding is stable from "
        "round 2 onwards.",
    )
    p.add_argument(
        "--rounds-drl",
        type=_positive_int,
        default=2,
        help="FL rounds for the federated DQN row. Was 3 historically — dropped "
        "to 2 because round 3 only adds ~0.01 macro F1 on realistic but doubles "
        "wall-time on Kaggle. Bump it back to 3 for the final defense run.",
    )
    p.add_argument(
        "--sequence-models",
        nargs="+",
        default=["lstm", "gru"],
        choices=["lstm", "gru"],
        help="Sequence baselines to run. Default includes LSTM because the GRU row alone is incomplete.",
    )
    p.add_argument("--seq-len", type=_positive_int, default=10)
    p.add_argument("--lstm-hidden-size", type=_positive_int, default=64)
    p.add_argument("--lstm-num-layers", type=_positive_int, default=1)
    p.add_argument("--seq-grad-clip", type=float, default=0.0)
    p.add_argument(
        "--include-improved-sequence",
        action="store_true",
        help="Also run LSTM/GRU with personalized head, pos_weight cap, and profile clustering.",
    )
    p.add_argument(
        "--seq-pos-weight-cap",
        nargs=2,
        type=float,
        default=[0.25, 4.0],
        metavar=("MIN", "MAX"),
        help="Cap used by --include-improved-sequence.",
    )
    p.add_argument(
        "--drl-local-timesteps",
        type=_positive_int,
        default=20_000,
        help="SB3 env steps per client per FL round. Default lowered from "
        "50_000 → 20_000: at 50k each DRL row takes ~25-40 min on a Kaggle "
        "T4 (eight clients × N rounds), at 20k it's ~10-15 min with macro F1 "
        "within 0.02-0.03 of the 50k number. Use --drl-local-timesteps 50000 "
        "for the final defense run.",
    )
    p.add_argument("--drl-window-size", type=_positive_int, default=10)
    p.add_argument("--drl-max-steps-episode", type=_positive_int, default=2000)
    p.add_argument("--drl-eval-episodes", type=_positive_int, default=12)
    p.add_argument(
        "--final-drl-personalize-timesteps",
        type=_non_negative_int,
        default=0,
        help="Optional per-client fine-tune budget for the final clustered HFL+DQN row.",
    )
    p.add_argument(
        "--skip-supervised",
        action="store_true",
        help="Skip MLP/LSTM/GRU rows and run only DRL rows.",
    )
    p.add_argument(
        "--skip-drl",
        action="store_true",
        help="Skip local-only/FedAvg/final DQN rows and run only supervised rows.",
    )
    args = p.parse_args()
    if args.seq_pos_weight_cap is not None:
        lo, hi = args.seq_pos_weight_cap
        if lo <= 0.0 or hi <= 0.0 or lo > hi:
            raise SystemExit("ERROR: --seq-pos-weight-cap requires 0 < MIN <= MAX.")
    return args


def _metric_row(
    *,
    approach: str,
    family: str,
    source: str,
    summary: Dict[str, Any],
    report_path: str,
    notes: str = "",
) -> Dict[str, Any]:
    return {
        "approach": approach,
        "family": family,
        "source": source,
        "macro_accuracy": float(summary.get("macro_test_accuracy", 0.0)),
        "macro_precision": float(summary.get("macro_test_precision", 0.0)),
        "macro_recall": float(summary.get("macro_test_recall", 0.0)),
        "macro_f1": float(summary.get("macro_test_f1", 0.0)),
        "macro_specificity": float(summary.get("macro_test_specificity", 0.0)),
        "macro_fpr": float(summary.get("macro_test_fpr", 0.0)),
        "macro_fnr": float(summary.get("macro_test_fnr", 0.0)),
        "macro_balanced_accuracy": float(summary.get("macro_test_balanced_accuracy", 0.0)),
        "macro_mcc": float(summary.get("macro_test_mcc", 0.0)),
        "weighted_accuracy": float(summary.get("weighted_test_accuracy", 0.0)),
        "weighted_precision": float(summary.get("weighted_test_precision", 0.0)),
        "weighted_recall": float(summary.get("weighted_test_recall", 0.0)),
        "weighted_f1": float(summary.get("weighted_test_f1", 0.0)),
        "micro_accuracy": float(summary.get("micro_test_accuracy", 0.0)),
        "micro_precision": float(summary.get("micro_test_precision", 0.0)),
        "micro_recall": float(summary.get("micro_test_recall", 0.0)),
        "micro_f1": float(summary.get("micro_test_f1", 0.0)),
        "micro_balanced_accuracy": float(summary.get("micro_test_balanced_accuracy", 0.0)),
        "total_tp": int(summary.get("total_tp", 0)),
        "total_tn": int(summary.get("total_tn", 0)),
        "total_fp": int(summary.get("total_fp", 0)),
        "total_fn": int(summary.get("total_fn", 0)),
        "observe_action_rate": float(summary.get("macro_observe_action_rate", 0.0)),
        "mean_observe_before_decision": float(
            summary.get("macro_mean_observe_before_decision", 0.0)
        ),
        "mean_episode_reward": float(summary.get("macro_mean_episode_reward", 0.0)),
        "report_path": report_path,
        "notes": notes,
    }


def _run_training(label: str, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    print(f"\n>>> Running {label} ...", flush=True)
    started = time.time()
    result = run_training_loop(**kwargs)
    elapsed = time.time() - started
    summary = result["summary"]["final_global_test_summary"]
    print(
        f"    macro F1={float(summary.get('macro_test_f1', 0.0)):.4f} "
        f"weighted F1={float(summary.get('weighted_test_f1', 0.0)):.4f} "
        f"({elapsed:.1f}s)",
        flush=True,
    )
    result["elapsed_seconds"] = round(elapsed, 3)
    return result


def _write_outputs(
    rows: List[Dict[str, Any]],
    failures: List[Dict[str, Any]],
    args: argparse.Namespace,
    *,
    partial: bool = False,
) -> None:
    """Persist the JSON + Markdown summaries.

    ``partial=True`` is used after each row inside the loop so that an
    interrupted Kaggle kernel still leaves the completed rows on disk; the
    final call (``partial=False``) writes the canonical end-of-run files.
    """
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "args": vars(args),
        "partial": bool(partial),
        "n_rows_so_far": len(rows),
        "rows": rows,
        "failures": failures,
    }
    SUMMARY_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines: List[str] = [
        "# Thesis baseline matrix",
        "",
        "Rows are generated from the screenshot baseline plan. Metrics include "
        "macro/weighted/micro views plus confusion-count-derived rates.",
        "",
        f"- Mode: `{args.mode}`",
        f"- Seed: `{args.seed}`",
        f"- Supervised rounds: `{args.rounds_supervised}`",
        f"- DRL rounds: `{args.rounds_drl}`",
        f"- DRL local timesteps: `{args.drl_local_timesteps}`",
        "",
        "| Approach | Family | Macro Acc | Macro Precision | Macro Recall | Macro F1 | "
        "Specificity | FPR | FNR | Bal. Acc | MCC | Weighted F1 | Micro F1 | "
        "TP | TN | FP | FN | Observe Rate | Mean Reward | Source | Notes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['approach']} | {r['family']} | "
            f"{float(r['macro_accuracy']):.4f} | "
            f"{float(r['macro_precision']):.4f} | "
            f"{float(r['macro_recall']):.4f} | "
            f"{float(r['macro_f1']):.4f} | "
            f"{float(r['macro_specificity']):.4f} | "
            f"{float(r['macro_fpr']):.4f} | "
            f"{float(r['macro_fnr']):.4f} | "
            f"{float(r['macro_balanced_accuracy']):.4f} | "
            f"{float(r['macro_mcc']):.4f} | "
            f"{float(r['weighted_f1']):.4f} | "
            f"{float(r['micro_f1']):.4f} | "
            f"{int(r['total_tp'])} | {int(r['total_tn'])} | "
            f"{int(r['total_fp'])} | {int(r['total_fn'])} | "
            f"{float(r['observe_action_rate']):.4f} | "
            f"{float(r['mean_episode_reward']):.2f} | "
            f"`{r['source']}` | {r['notes']} |"
        )
    if failures:
        lines.extend(["", "## Failures", ""])
        for f in failures:
            lines.append(f"- `{f['label']}`: `{f['error']}`")
    lines.append("")
    SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    common = dict(
        mode=str(args.mode),
        min_flows=int(args.min_flows),
        n_fogs=int(args.n_fogs),
        max_clients=int(args.max_clients),
        local_epochs=int(args.local_epochs),
        learning_rate=float(args.learning_rate),
        batch_size=int(args.batch_size),
        device=device,
        seed=int(args.seed),
        aggregator="fedavg",
        prox_mu=0.0,
        availability_profile="none",
        min_active_clients=1,
    )

    if not args.skip_supervised:
        supervised_jobs: List[tuple[str, str, Dict[str, Any], str]] = [
            (
                "HFL without DRL (MLP)",
                "hfl_without_drl",
                dict(common, local_model="mlp", rounds=int(args.rounds_supervised)),
                "Supervised HFL architecture baseline.",
            )
        ]
        for lm in args.sequence_models:
            supervised_jobs.append(
                (
                    f"HFL without DRL ({lm.upper()})",
                    f"hfl_sequence_{lm}",
                    dict(
                        common,
                        local_model=lm,
                        seq_len=int(args.seq_len),
                        rounds=int(args.rounds_supervised),
                        lstm_hidden_size=int(args.lstm_hidden_size),
                        lstm_num_layers=int(args.lstm_num_layers),
                        seq_grad_clip=float(args.seq_grad_clip),
                    ),
                    "Sequence supervised baseline.",
                )
            )
            if args.include_improved_sequence:
                supervised_jobs.append(
                    (
                        f"Improved HFL without DRL ({lm.upper()})",
                        f"improved_hfl_sequence_{lm}",
                        dict(
                            common,
                            local_model=lm,
                            seq_len=int(args.seq_len),
                            rounds=int(args.rounds_supervised),
                            lstm_hidden_size=int(args.lstm_hidden_size),
                            lstm_num_layers=int(args.lstm_num_layers),
                            seq_grad_clip=float(args.seq_grad_clip),
                            personalize_head=True,
                            pos_weight_cap=tuple(float(x) for x in args.seq_pos_weight_cap),
                            cluster_strategy="profile",
                        ),
                        "Personalized head + capped pos_weight + profile clustering.",
                    )
                )
        for sup_idx, (label, family, kwargs, notes) in enumerate(supervised_jobs, start=1):
            print(
                f"\n[{sup_idx}/{len(supervised_jobs)}] supervised row: {label}",
                flush=True,
            )
            try:
                result = _run_training(label, kwargs)
                row = _metric_row(
                    approach=label,
                    family=family,
                    source=str(result["report_path"]),
                    summary=result["summary"]["final_global_test_summary"],
                    report_path=str(result["report_path"]),
                    notes=notes,
                )
                rows.append(row)
                # Echo headline numbers to stdout so the Kaggle log keeps them
                # even if the working dir is wiped before download.
                print(
                    f"    {label}: macro_f1={row.get('macro_f1')}  "
                    f"weighted_f1={row.get('weighted_f1')}  "
                    f"accuracy={row.get('accuracy')}",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"    FAILED: {exc}", file=sys.stderr)
                failures.append({"label": label, "error": repr(exc)})
            # Persist after every row so a killed Kaggle kernel still keeps
            # all completed rows on disk (a matrix run is 30+ min — losing
            # all progress because the kernel timed out at the last row is
            # the exact scenario this guards against).
            _write_outputs(rows, failures, args, partial=True)

    if not args.skip_drl:
        dqn_common = dict(
            common,
            local_model="drl_dqn",
            rounds=int(args.rounds_drl),
            local_epochs=1,
            drl_local_timesteps=int(args.drl_local_timesteps),
            drl_window_size=int(args.drl_window_size),
            drl_max_steps_episode=int(args.drl_max_steps_episode),
            drl_eval_episodes=int(args.drl_eval_episodes),
            drl_best_local_baseline=True,
        )
        print("\n[drl-row] FedAvg + DQN / Local-only DQN", flush=True)
        try:
            result = _run_training("FedAvg + DQN", dqn_common)
            summary = result["summary"]
            report_path = str(result["report_path"])
            best_local = (
                (summary.get("drl_policy_baselines") or {}).get("best_last_local_policy")
                or {}
            )
            if best_local:
                local_row = _metric_row(
                    approach="Local-only DQN",
                    family="local_only_dqn",
                    source=report_path,
                    summary=best_local,
                    report_path=report_path,
                    notes=(
                        "Best final local policy from the same DQN run; "
                        f"policy client={best_local.get('policy_client_id', '')}."
                    ),
                )
                rows.append(local_row)
                print(
                    f"    Local-only DQN: macro_f1={local_row.get('macro_f1')}  "
                    f"weighted_f1={local_row.get('weighted_f1')}",
                    flush=True,
                )
            dqn_row = _metric_row(
                approach="FedAvg + DQN",
                family="fedavg_dqn",
                source=report_path,
                summary=summary["final_global_test_summary"],
                report_path=report_path,
                notes="Vanilla shared-policy FedAvg across all selected clients.",
            )
            rows.append(dqn_row)
            print(
                f"    FedAvg + DQN: macro_f1={dqn_row.get('macro_f1')}  "
                f"weighted_f1={dqn_row.get('weighted_f1')}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"    FAILED: {exc}", file=sys.stderr)
            failures.append({"label": "FedAvg + DQN / Local-only DQN", "error": repr(exc)})
        _write_outputs(rows, failures, args, partial=True)

        print("\n[drl-row] Final HFL + DQN", flush=True)
        try:
            final_kwargs = dict(
                dqn_common,
                cluster_strategy="profile",
                drl_personalize_finetune_timesteps=int(
                    args.final_drl_personalize_timesteps
                ),
            )
            result = _run_training("Final HFL + DQN", final_kwargs)
            final_row = _metric_row(
                approach="Final HFL + DQN",
                family="final_hfl_dqn",
                source=str(result["report_path"]),
                summary=result["summary"]["final_global_test_summary"],
                report_path=str(result["report_path"]),
                notes=(
                    "Profile-clustered policy FedAvg"
                    + (
                        f" + {args.final_drl_personalize_timesteps} personalize timesteps."
                        if int(args.final_drl_personalize_timesteps) > 0
                        else "."
                    )
                ),
            )
            rows.append(final_row)
            print(
                f"    Final HFL + DQN: macro_f1={final_row.get('macro_f1')}  "
                f"weighted_f1={final_row.get('weighted_f1')}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"    FAILED: {exc}", file=sys.stderr)
            failures.append({"label": "Final HFL + DQN", "error": repr(exc)})
        _write_outputs(rows, failures, args, partial=True)

    _write_outputs(rows, failures, args, partial=False)
    print(f"\n[baseline-matrix] wrote {SUMMARY_JSON.relative_to(PROJECT_ROOT)}")
    print(f"[baseline-matrix] wrote {SUMMARY_MD.relative_to(PROJECT_ROOT)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
