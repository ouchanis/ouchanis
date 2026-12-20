"""Phase 4 sequence-length sweep for federated LSTM/GRU.

Runs the thesis-friendly window-size grid for recurrent local trainers:

    seq_len = 5, 10, 20, 30

The sweep targets the realistic per-IP partition by default because that is
where sequence length matters most: shorter windows react faster and preserve
more samples, while longer windows expose more temporal context but shrink the
usable sequence set.

Example:

    python federated/scripts/run_phase4_sequence_length_sweep.py --device cpu

With heterogeneity mitigations enabled:

    python federated/scripts/run_phase4_sequence_length_sweep.py \
        --personalized-head --seq-pos-weight-cap 0.25 4.0 --cluster-strategy profile
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated.orchestration.hfl_simulation import run_training_loop  # noqa: E402
from federated.scripts.run_hfl_training import resolve_device  # noqa: E402

DEFAULT_LOCAL_MODELS: Tuple[str, ...] = ("lstm", "gru")
DEFAULT_SEQ_LENS: Tuple[int, ...] = (5, 10, 20, 30)
SUMMARY_DIR = PROJECT_ROOT / "reports" / "phase4"
SUMMARY_JSON = SUMMARY_DIR / "sequence_length_sweep_summary.json"
SUMMARY_MD = SUMMARY_DIR / "sequence_length_sweep_summary.md"


def _parse_seq_len(value: str) -> int:
    try:
        seq_len = int(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"seq_len must be an integer, got {value!r}") from e
    if seq_len < 2:
        raise argparse.ArgumentTypeError(f"seq_len must be >= 2, got {seq_len}")
    return seq_len


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run seq_len grid for federated LSTM/GRU and write a summary.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--local-models",
        nargs="+",
        default=list(DEFAULT_LOCAL_MODELS),
        choices=["lstm", "gru"],
    )
    p.add_argument(
        "--seq-lens",
        nargs="+",
        type=_parse_seq_len,
        default=list(DEFAULT_SEQ_LENS),
        metavar="N",
    )
    p.add_argument(
        "--mode",
        default="realistic",
        choices=["controlled", "semi_controlled", "realistic"],
    )
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--local-epochs", type=int, default=2)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lstm-hidden-size", type=int, default=64)
    p.add_argument("--lstm-num-layers", type=int, default=1)
    p.add_argument("--seq-grad-clip", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-clients", type=int, default=8)
    p.add_argument("--n-fogs", type=int, default=1)
    p.add_argument("--device", default="auto")
    p.add_argument(
        "--seq-pos-weight-cap",
        nargs=2,
        type=float,
        default=None,
        metavar=("MIN", "MAX"),
        help="Optional clamp for per-client BCE pos_weight=neg/pos.",
    )
    p.add_argument(
        "--personalized-head",
        action="store_true",
        help="FedAvg the recurrent encoder while keeping each client's fc.* head private.",
    )
    p.add_argument(
        "--cluster-strategy",
        choices=["none", "profile"],
        default="none",
        help="With 'profile', aggregate mixed/malicious-only/benign-only clients separately.",
    )
    args = p.parse_args()
    if args.rounds < 1:
        raise SystemExit("ERROR: --rounds must be >= 1.")
    if args.seq_pos_weight_cap is not None:
        lo, hi = args.seq_pos_weight_cap
        if lo <= 0.0 or hi <= 0.0 or lo > hi:
            raise SystemExit("ERROR: --seq-pos-weight-cap requires 0 < MIN <= MAX.")
    return args


def _run_one(
    *,
    local_model: str,
    seq_len: int,
    mode: str,
    common: Dict[str, object],
) -> Dict[str, object]:
    started = time.time()
    result = run_training_loop(
        mode=mode,
        local_model=local_model,
        seq_len=int(seq_len),
        **common,
    )
    elapsed = time.time() - started
    summary = result["summary"]
    test_summary = summary["final_global_test_summary"]
    return {
        "local_model": local_model,
        "mode": mode,
        "seq_len": int(summary["seq_len"]),
        "rounds": int(summary["rounds"]),
        "personalize_head": bool(summary.get("personalize_head")),
        "cluster_strategy": str(summary.get("cluster_strategy", "none")),
        "pos_weight_cap": summary.get("pos_weight_cap"),
        "n_selected_clients": int(summary["n_selected_clients"]),
        "global_feature_dim": int(summary["global_feature_dim"]),
        "macro_test_accuracy": float(test_summary["macro_test_accuracy"]),
        "macro_test_precision": float(test_summary.get("macro_test_precision", 0.0)),
        "macro_test_recall": float(test_summary.get("macro_test_recall", 0.0)),
        "macro_test_f1": float(test_summary["macro_test_f1"]),
        "macro_test_specificity": float(test_summary.get("macro_test_specificity", 0.0)),
        "macro_test_fpr": float(test_summary.get("macro_test_fpr", 0.0)),
        "macro_test_fnr": float(test_summary.get("macro_test_fnr", 0.0)),
        "macro_test_balanced_accuracy": float(
            test_summary.get("macro_test_balanced_accuracy", 0.0)
        ),
        "macro_test_mcc": float(test_summary.get("macro_test_mcc", 0.0)),
        "weighted_test_accuracy": float(test_summary["weighted_test_accuracy"]),
        "weighted_test_precision": float(test_summary.get("weighted_test_precision", 0.0)),
        "weighted_test_recall": float(test_summary.get("weighted_test_recall", 0.0)),
        "weighted_test_f1": float(test_summary["weighted_test_f1"]),
        "micro_test_f1": float(test_summary.get("micro_test_f1", 0.0)),
        "total_tp": int(test_summary.get("total_tp", 0)),
        "total_tn": int(test_summary.get("total_tn", 0)),
        "total_fp": int(test_summary.get("total_fp", 0)),
        "total_fn": int(test_summary.get("total_fn", 0)),
        "report_path": str(result["report_path"]),
        "elapsed_seconds": round(elapsed, 3),
    }


def _print_table(rows: List[Dict[str, object]]) -> None:
    print()
    print("=" * 88)
    print("Phase 4 - sequence length sweep")
    print("=" * 88)
    header = (
        f"{'Model':<8} {'Mode':<14} {'Seq':>5} {'Rounds':>6} "
        f"{'Macro F1':>10} {'Prec':>7} {'Rec':>7} {'FPR':>7} "
        f"{'FNR':>7} {'MCC':>7} {'Weighted F1':>13}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{str(row['local_model']):<8} "
            f"{str(row['mode']):<14} "
            f"{int(row['seq_len']):>5} "
            f"{int(row['rounds']):>6} "
            f"{float(row['macro_test_f1']):>10.4f} "
            f"{float(row['macro_test_precision']):>7.4f} "
            f"{float(row['macro_test_recall']):>7.4f} "
            f"{float(row['macro_test_fpr']):>7.4f} "
            f"{float(row['macro_test_fnr']):>7.4f} "
            f"{float(row['macro_test_mcc']):>7.4f} "
            f"{float(row['weighted_test_f1']):>13.4f}"
        )
    print()


def _write_markdown(rows: List[Dict[str, object]], args: argparse.Namespace) -> None:
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        "# Phase 4 - Sequence length sweep",
        "",
        "Federated recurrent-local-model sweep over `seq_len = "
        + ", ".join(f"`{x}`" for x in args.seq_lens)
        + "`. Short windows preserve more training examples and react faster; "
        "long windows add temporal context but reduce usable samples.",
        "",
        f"- Mode: `{args.mode}`",
        f"- Seed: `{args.seed}`",
        f"- Rounds: `{args.rounds}`",
        f"- Local epochs: `{args.local_epochs}`",
        f"- LR: `{args.learning_rate}`",
        f"- Batch: `{args.batch_size}`",
        f"- Personalized head: `{bool(args.personalized_head)}`",
        f"- Cluster strategy: `{args.cluster_strategy}`",
        f"- Pos weight cap: `{args.seq_pos_weight_cap}`",
        "",
        "## Results",
        "",
        "| Local model | Seq len | Macro Acc | Macro Precision | Macro Recall | "
        "Macro F1 | Macro Specificity | FPR | FNR | Bal. Acc | MCC | "
        "Weighted F1 | TP | TN | FP | FN | Report |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {str(r['local_model']).upper()} | {int(r['seq_len'])} | "
            f"{float(r['macro_test_accuracy']):.4f} | "
            f"{float(r['macro_test_precision']):.4f} | "
            f"{float(r['macro_test_recall']):.4f} | "
            f"{float(r['macro_test_f1']):.4f} | "
            f"{float(r['macro_test_specificity']):.4f} | "
            f"{float(r['macro_test_fpr']):.4f} | "
            f"{float(r['macro_test_fnr']):.4f} | "
            f"{float(r['macro_test_balanced_accuracy']):.4f} | "
            f"{float(r['macro_test_mcc']):.4f} | "
            f"{float(r['weighted_test_f1']):.4f} | "
            f"{int(r['total_tp'])} | {int(r['total_tn'])} | "
            f"{int(r['total_fp'])} | {int(r['total_fn'])} | "
            f"`{r['report_path']}` |"
        )
    lines.append("")
    SUMMARY_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    resolved_device = resolve_device(args.device)

    common: Dict[str, object] = dict(
        n_fogs=args.n_fogs,
        max_clients=args.max_clients,
        local_epochs=args.local_epochs,
        rounds=args.rounds,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        device=resolved_device,
        seed=args.seed,
        aggregator="fedavg",
        prox_mu=0.0,
        availability_profile="none",
        min_active_clients=1,
        lstm_hidden_size=args.lstm_hidden_size,
        lstm_num_layers=args.lstm_num_layers,
        seq_grad_clip=args.seq_grad_clip,
        pos_weight_cap=(
            tuple(float(x) for x in args.seq_pos_weight_cap)
            if args.seq_pos_weight_cap is not None
            else None
        ),
        personalize_head=bool(args.personalized_head),
        cluster_strategy=str(args.cluster_strategy),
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

    for local_model in args.local_models:
        for seq_len in args.seq_lens:
            label = f"{local_model.upper()} | seq_len={seq_len}"
            print(f"\n>>> Running {label} ...", flush=True)
            try:
                row = _run_one(
                    local_model=local_model,
                    seq_len=int(seq_len),
                    mode=str(args.mode),
                    common=common,
                )
                rows.append(row)
                print(
                    f"    macro F1 = {row['macro_test_f1']:.4f}  "
                    f"weighted F1 = {row['weighted_test_f1']:.4f}  "
                    f"({row['elapsed_seconds']:.1f}s)",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"    FAILED: {exc}", file=sys.stderr)
                failures.append(
                    {
                        "local_model": local_model,
                        "seq_len": int(seq_len),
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
