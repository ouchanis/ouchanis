"""Phase 4 calibration runner — pin the right (rounds, clip) for federated LSTM/GRU.

The Phase-4 ablation showed that the original ``--rounds 15 --seq-grad-clip 1.0``
combination is *worse on realistic non-IID* than the pre-Phase-3 baseline of
``--rounds 5 --seq-grad-clip 0.0``. To pick a defensible thesis config, this
script runs the smallest grid that isolates each variable independently:

    A) rounds=5,  clip=0.0   <- reproduces the original published baseline
    B) rounds=5,  clip=1.0   <- isolates clipping at fixed rounds
    C) rounds=15, clip=0.0   <- isolates round count at no clipping
    D) rounds=15, clip=5.0   <- standard PyTorch-tutorial RNN clipping + extra rounds

Why this grid:

- Rows A vs C: does *more rounds alone* help on per-IP non-IID? FedAvg drift
  literature (Karimireddy et al., SCAFFOLD 2020) predicts diminishing or
  negative returns — this directly tests that prediction.
- Rows A vs B: does *clipping alone* at the conservative ``1.0`` value help?
- Rows C vs D: at 15 rounds, does the looser textbook-RNN clip ``5.0`` help
  more than no clip? (Aggressive ``1.0`` was already shown to hurt.)

Whichever row matches or beats A on realistic becomes the Phase-4 frozen
config. If none do, the honest finding is **"federated sequence trainers
plateau at the 5-round, no-clip configuration on realistic per-IP
partitions"** — also a defensible result, and the kind of negative finding
a jury actively respects.

Runs both LSTM and GRU for each grid cell (8 runs total). On a Kaggle T4
each cell finishes in ~30–90 s, so the whole grid is well under 15 minutes.
The result is written to ``reports/phase4/sequence_calibration.{json,md}``
so the deck and chapter regenerators can pick the numbers up programmatically.

Usage::

    !cd /kaggle/working/SEC_DT_MALWARE_DETECTION && \
        python federated/scripts/run_phase4_seq_calibration.py

Limit to a single model::

    python federated/scripts/run_phase4_seq_calibration.py --local-models lstm

Override the grid::

    python federated/scripts/run_phase4_seq_calibration.py \
        --grid 5,0.0 5,1.0 10,0.0 15,0.0 15,5.0

Realistic mode is the default and the only mode the calibration runs
because (a) it is where the regression appears, and (b) the controlled /
semi_controlled rows are already clean across all configs in the
sequence-ablation summary.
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

DEFAULT_GRID: Tuple[Tuple[int, float], ...] = (
    (5, 0.0),
    (5, 1.0),
    (15, 0.0),
    (15, 5.0),
)
DEFAULT_LOCAL_MODELS: Tuple[str, ...] = ("lstm", "gru")
SUMMARY_DIR = PROJECT_ROOT / "reports" / "phase4"
SUMMARY_JSON = SUMMARY_DIR / "sequence_calibration.json"
SUMMARY_MD = SUMMARY_DIR / "sequence_calibration.md"


def _parse_grid_cell(spec: str) -> Tuple[int, float]:
    """Parse a ``rounds,clip`` argument like ``"15,5.0"``."""
    if "," not in spec:
        raise argparse.ArgumentTypeError(
            f"Grid cell {spec!r} must be 'ROUNDS,CLIP' (e.g. '15,5.0')."
        )
    rounds_s, clip_s = spec.split(",", 1)
    try:
        rounds = int(rounds_s)
        clip = float(clip_s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"Grid cell {spec!r} must be 'ROUNDS,CLIP' integers/floats."
        ) from e
    if rounds < 1:
        raise argparse.ArgumentTypeError(f"rounds must be >= 1 (got {rounds}).")
    if clip < 0.0:
        raise argparse.ArgumentTypeError(f"clip must be >= 0.0 (got {clip}).")
    return rounds, clip


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Phase 4 (rounds, seq_grad_clip) calibration for federated "
            "LSTM/GRU on the realistic non-IID partition."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--local-models",
        nargs="+",
        default=list(DEFAULT_LOCAL_MODELS),
        choices=["lstm", "gru"],
    )
    p.add_argument(
        "--mode",
        default="realistic",
        choices=["controlled", "semi_controlled", "realistic"],
        help="Single partition mode for the calibration grid (default: "
        "realistic — the failing mode).",
    )
    p.add_argument(
        "--grid",
        nargs="+",
        type=_parse_grid_cell,
        default=list(DEFAULT_GRID),
        metavar="ROUNDS,CLIP",
        help="Grid cells, each as 'ROUNDS,CLIP'. Default grid: "
        "5,0.0 (baseline), 5,1.0 (isolate clip), 15,0.0 (isolate rounds), "
        "15,5.0 (looser textbook clip + extra rounds).",
    )
    p.add_argument("--local-epochs", type=int, default=2)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=10)
    p.add_argument("--lstm-hidden-size", type=int, default=64)
    p.add_argument("--lstm-num-layers", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-clients", type=int, default=8)
    p.add_argument("--n-fogs", type=int, default=1)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def _run_one(
    *,
    local_model: str,
    mode: str,
    rounds: int,
    seq_grad_clip: float,
    common: Dict[str, object],
) -> Dict[str, object]:
    """Run a single grid cell and return its summary row."""
    started = time.time()
    result = run_training_loop(
        mode=mode,
        local_model=local_model,
        rounds=int(rounds),
        seq_grad_clip=float(seq_grad_clip),
        **common,
    )
    elapsed = time.time() - started

    summary = result["summary"]
    test_summary = summary["final_global_test_summary"]
    return {
        "local_model": local_model,
        "mode": mode,
        "rounds": int(summary["rounds"]),
        "seq_grad_clip": float(seq_grad_clip),
        "n_selected_clients": int(summary["n_selected_clients"]),
        "global_feature_dim": int(summary["global_feature_dim"]),
        "macro_test_accuracy": float(test_summary["macro_test_accuracy"]),
        "macro_test_f1": float(test_summary["macro_test_f1"]),
        "weighted_test_accuracy": float(test_summary["weighted_test_accuracy"]),
        "weighted_test_f1": float(test_summary["weighted_test_f1"]),
        "report_path": str(result["report_path"]),
        "elapsed_seconds": round(elapsed, 3),
    }


def _print_table(rows: List[Dict[str, object]]) -> None:
    """Pretty-print rows on stdout, sorted by Macro F1 (descending) per model."""
    print()
    print("=" * 92)
    print("Phase 4 — sequence calibration (LSTM/GRU on realistic by default)")
    print("=" * 92)
    header = (
        f"{'Local model':<10} {'Rounds':>6} {'Clip':>6} "
        f"{'Macro F1':>10} {'Weighted F1':>13} {'Δ vs A (5,0.0)':>16}"
    )
    print(header)
    print("-" * len(header))
    # Group by local_model, anchor each group on its (rounds=5, clip=0.0) cell.
    by_model: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        by_model.setdefault(str(row["local_model"]), []).append(row)
    for model, model_rows in by_model.items():
        baseline = next(
            (
                r
                for r in model_rows
                if int(r["rounds"]) == 5 and float(r["seq_grad_clip"]) == 0.0
            ),
            None,
        )
        baseline_f1 = float(baseline["macro_test_f1"]) if baseline is not None else None
        for r in model_rows:
            delta = ""
            if baseline_f1 is not None:
                delta = f"{float(r['macro_test_f1']) - baseline_f1:+.4f}"
            print(
                f"{model:<10} "
                f"{int(r['rounds']):>6} "
                f"{float(r['seq_grad_clip']):>6.2f} "
                f"{float(r['macro_test_f1']):>10.4f} "
                f"{float(r['weighted_test_f1']):>13.4f} "
                f"{delta:>16}"
            )
        print()


def _write_markdown(rows: List[Dict[str, object]], args: argparse.Namespace) -> None:
    """Persist a thesis-ready Markdown summary alongside the JSON."""
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    lines.append(
        "# Phase 4 — Sequence calibration (federated LSTM/GRU, "
        f"`{args.mode}`)"
    )
    lines.append("")
    lines.append(
        "Smallest grid that isolates the two retained Phase-3 changes "
        "(`rounds`, `seq_grad_clip`) so we can pin the right thesis "
        "config without speculating. Anchor row is the original "
        "pre-Phase-3 baseline `(rounds=5, clip=0.0)`. Class imbalance "
        "is handled by `BCEWithLogitsLoss(pos_weight=neg/pos)` only."
    )
    lines.append("")
    lines.append(
        f"- Mode: `{args.mode}`  · Seed: `{args.seed}`  · Local epochs: "
        f"`{args.local_epochs}`  · LR: `{args.learning_rate}`  · Batch: "
        f"`{args.batch_size}`  · Seq len: `{args.seq_len}`  · "
        f"Hidden: `{args.lstm_hidden_size}`  · Layers: `{args.lstm_num_layers}`"
    )
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append(
        "| Local model | Rounds | Clip | Macro Acc | Macro F1 | "
        "Weighted Acc | Weighted F1 | Δ Macro F1 vs (5, 0.0) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    by_model: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        by_model.setdefault(str(row["local_model"]), []).append(row)
    for model, model_rows in by_model.items():
        baseline = next(
            (
                r
                for r in model_rows
                if int(r["rounds"]) == 5 and float(r["seq_grad_clip"]) == 0.0
            ),
            None,
        )
        baseline_f1 = float(baseline["macro_test_f1"]) if baseline is not None else None
        for r in model_rows:
            delta_str = "—"
            if baseline_f1 is not None:
                delta_str = f"{float(r['macro_test_f1']) - baseline_f1:+.4f}"
            lines.append(
                f"| {model.upper()} | {int(r['rounds'])} | "
                f"{float(r['seq_grad_clip']):.2f} | "
                f"{float(r['macro_test_accuracy']):.4f} | "
                f"{float(r['macro_test_f1']):.4f} | "
                f"{float(r['weighted_test_accuracy']):.4f} | "
                f"{float(r['weighted_test_f1']):.4f} | {delta_str} |"
            )
    lines.append("")
    lines.append("## Source JSON paths")
    lines.append("")
    for r in rows:
        lines.append(
            f"- `{r['local_model']}` rounds={int(r['rounds'])} "
            f"clip={float(r['seq_grad_clip']):.2f} -> `{r['report_path']}`"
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
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        device=resolved_device,
        seed=args.seed,
        aggregator="fedavg",
        prox_mu=0.0,
        availability_profile="none",
        min_active_clients=1,
        seq_len=args.seq_len,
        lstm_hidden_size=args.lstm_hidden_size,
        lstm_num_layers=args.lstm_num_layers,
    )

    rows: List[Dict[str, object]] = []
    failures: List[Tuple[str, int, float, str]] = []

    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)

    def _persist(*, partial: bool) -> None:
        """Snapshot the current results to disk.

        Called after every grid cell with ``partial=True`` so a killed Kaggle
        kernel still leaves the completed rows on disk. Final call is
        ``partial=False`` to mark the run complete.
        """
        payload = {
            "args": {**vars(args), "grid": [list(c) for c in args.grid]},
            "device": resolved_device,
            "partial": bool(partial),
            "n_rows_so_far": len(rows),
            "rows": rows,
            "failures": [
                {
                    "local_model": lm,
                    "rounds": rd,
                    "seq_grad_clip": cp,
                    "error": err,
                }
                for lm, rd, cp, err in failures
            ],
        }
        SUMMARY_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _write_markdown(rows, args)

    for local_model in args.local_models:
        for rounds, clip in args.grid:
            label = f"{local_model.upper()} | rounds={rounds} | clip={clip}"
            print(f"\n>>> Running {label} ...", flush=True)
            try:
                row = _run_one(
                    local_model=local_model,
                    mode=args.mode,
                    rounds=int(rounds),
                    seq_grad_clip=float(clip),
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
                failures.append((local_model, int(rounds), float(clip), repr(exc)))
            _persist(partial=True)

    _print_table(rows)
    _persist(partial=False)

    print(f"\n[phase4] wrote {SUMMARY_JSON.relative_to(PROJECT_ROOT)}")
    print(f"[phase4] wrote {SUMMARY_MD.relative_to(PROJECT_ROOT)}")

    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
