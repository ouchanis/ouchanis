"""Phase 4 sequence-model ablation runner (LSTM vs GRU).

Runs all sequence-trainer configurations needed for the thesis defense
slides in one shot:

- LSTM and GRU as federated local trainers,
- across the three partition modes (controlled, semi_controlled, realistic),
- with the calibrated thesis defaults pinned by Phase-4
  (``--rounds 5`` and ``--seq-grad-clip 0.0``; see
  ``reports/phase4/sequence_calibration.md`` for the underlying grid),
- bit-reproducible with a fixed seed (default 42).

Each run writes its own JSON under ``federated/reports/`` and a tag in
its filename (``..._lm_lstm_seed42_r15.json`` /
``..._lm_gru_seed42_r15.json``). After all runs finish, this script
emits a consolidated summary table to stdout and to
``reports/phase4/sequence_ablation_summary.{json,md}`` so the deck and
chapter regenerators (``make_figures.py`` /``make_presentation.py``)
can pick the numbers up programmatically.

Usage on Kaggle (GPU notebook)::

    !cd /kaggle/working/SEC_DT_MALWARE_DETECTION && \
        python federated/scripts/run_phase4_sequence_ablation.py

Local CPU::

    python federated/scripts/run_phase4_sequence_ablation.py --device cpu

The script is idempotent — re-running overwrites the JSON / Markdown
summary in place. It does not run the MLP, FedProx, or DRL ablations:
those have their own dedicated scripts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated.orchestration.hfl_simulation import run_training_loop  # noqa: E402
from federated.scripts.run_hfl_training import resolve_device  # noqa: E402

DEFAULT_MODES = ("controlled", "semi_controlled", "realistic")
DEFAULT_LOCAL_MODELS = ("lstm", "gru")
SUMMARY_DIR = PROJECT_ROOT / "reports" / "phase4"
SUMMARY_JSON = SUMMARY_DIR / "sequence_ablation_summary.json"
SUMMARY_MD = SUMMARY_DIR / "sequence_ablation_summary.md"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Run LSTM and GRU federated ablations across the three "
            "partition modes and write a consolidated thesis-ready summary."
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
        "--modes",
        nargs="+",
        default=list(DEFAULT_MODES),
        choices=["controlled", "semi_controlled", "realistic"],
    )
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--local-epochs", type=int, default=2)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=10)
    p.add_argument("--lstm-hidden-size", type=int, default=64)
    p.add_argument("--lstm-num-layers", type=int, default=1)
    p.add_argument(
        "--seq-grad-clip",
        type=float,
        default=0.0,
        help="Max-norm for gradient clipping on the sequence local trainer "
        "(0.0 disables, the project default; 1.0 conservative, 5.0 PyTorch "
        "tutorial). Phase-4 calibration found 1.0 net-negative on realistic.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-clients", type=int, default=8)
    p.add_argument("--n-fogs", type=int, default=1)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def _run_one(
    *,
    local_model: str,
    mode: str,
    common: Dict[str, object],
) -> Dict[str, object]:
    """Run a single (local_model, mode) configuration and return its summary."""
    started = time.time()
    result = run_training_loop(mode=mode, local_model=local_model, **common)
    elapsed = time.time() - started

    summary = result["summary"]
    test_summary = summary["final_global_test_summary"]
    return {
        "local_model": local_model,
        "mode": mode,
        "rounds": int(summary["rounds"]),
        "n_selected_clients": int(summary["n_selected_clients"]),
        "global_feature_dim": int(summary["global_feature_dim"]),
        "macro_test_accuracy": float(test_summary["macro_test_accuracy"]),
        "macro_test_f1": float(test_summary["macro_test_f1"]),
        "weighted_test_accuracy": float(test_summary["weighted_test_accuracy"]),
        "weighted_test_f1": float(test_summary["weighted_test_f1"]),
        "report_path": str(result["report_path"]),
        "elapsed_seconds": round(elapsed, 3),
    }


def _print_summary_table(rows: List[Dict[str, object]]) -> None:
    """Pretty-print rows as a fixed-width table on stdout."""
    print()
    print("=" * 78)
    print("Phase 4 — sequence ablation summary")
    print("=" * 78)
    header = f"{'Local model':<10} {'Mode':<18} {'Rounds':>6} {'Macro F1':>10} {'Weighted F1':>13}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{str(row['local_model']):<10} "
            f"{str(row['mode']):<18} "
            f"{int(row['rounds']):>6} "
            f"{float(row['macro_test_f1']):>10.4f} "
            f"{float(row['weighted_test_f1']):>13.4f}"
        )
    print()


def _write_markdown(rows: List[Dict[str, object]], args: argparse.Namespace) -> None:
    """Persist a thesis-ready Markdown summary alongside the JSON."""
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    lines: List[str] = []
    lines.append("# Phase 4 — Sequence ablation summary (LSTM vs GRU, federated)")
    lines.append("")
    lines.append(
        "Reproducible run of the recurrent local trainers across all three "
        "partition modes with the calibrated thesis defaults: "
        "**5 federated rounds**, ``--seq-grad-clip 0.0`` (no clipping). "
        "Both knobs are pinned by Phase-4 calibration "
        "(``reports/phase4/sequence_calibration.md``): the clipping cap "
        "is never reached in practice, and going to 15 rounds costs LSTM "
        "~0.126 macro F1 on realistic non-IID. Class imbalance is "
        "handled by ``BCEWithLogitsLoss(pos_weight=neg/pos)`` only — "
        "earlier experiments with an additional "
        "``WeightedRandomSampler`` double-corrected the loss signal and "
        "were removed (see "
        "``reports/phase4/sequence_balanced_sampler_negative_result.md``)."
    )
    lines.append("")
    lines.append(
        f"- Seed: `{args.seed}`  · Rounds: `{args.rounds}`  · "
        f"Local epochs: `{args.local_epochs}`  · LR: `{args.learning_rate}`  · "
        f"Batch: `{args.batch_size}`  · Seq len: `{args.seq_len}`  · "
        f"`--seq-grad-clip` `{args.seq_grad_clip}`"
    )
    lines.append(
        f"- Hidden size: `{args.lstm_hidden_size}`  · Layers: "
        f"`{args.lstm_num_layers}`  · Max clients: `{args.max_clients}`  · "
        f"n_fogs: `{args.n_fogs}`"
    )
    lines.append("")
    lines.append("## Results table")
    lines.append("")
    lines.append("| Local model | Mode | Rounds | Macro Acc | Macro F1 | Weighted Acc | Weighted F1 |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for r in rows:
        lines.append(
            f"| {r['local_model'].upper()} | {r['mode']} | {int(r['rounds'])} | "
            f"{float(r['macro_test_accuracy']):.4f} | {float(r['macro_test_f1']):.4f} | "
            f"{float(r['weighted_test_accuracy']):.4f} | {float(r['weighted_test_f1']):.4f} |"
        )
    lines.append("")
    lines.append("## Source JSON paths")
    lines.append("")
    for r in rows:
        lines.append(f"- `{r['local_model']}` / `{r['mode']}` -> `{r['report_path']}`")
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
        seq_len=args.seq_len,
        lstm_hidden_size=args.lstm_hidden_size,
        lstm_num_layers=args.lstm_num_layers,
        seq_grad_clip=args.seq_grad_clip,
    )

    rows: List[Dict[str, object]] = []
    failures: List[Tuple[str, str, str]] = []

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
            "failures": [
                {"local_model": lm, "mode": md, "error": err}
                for lm, md, err in failures
            ],
        }
        SUMMARY_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _write_markdown(rows, args)

    for local_model in args.local_models:
        for mode in args.modes:
            label = f"{local_model.upper()} / {mode}"
            print(f"\n>>> Running {label} ...", flush=True)
            try:
                row = _run_one(local_model=local_model, mode=mode, common=common)
                rows.append(row)
                print(
                    f"    macro F1 = {row['macro_test_f1']:.4f}  "
                    f"weighted F1 = {row['weighted_test_f1']:.4f}  "
                    f"({row['elapsed_seconds']:.1f}s)",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"    FAILED: {exc}", file=sys.stderr)
                failures.append((local_model, mode, repr(exc)))
            _persist(partial=True)

    _print_summary_table(rows)
    _persist(partial=False)

    print(f"[phase4] wrote {SUMMARY_JSON.relative_to(PROJECT_ROOT)}")
    print(f"[phase4] wrote {SUMMARY_MD.relative_to(PROJECT_ROOT)}")

    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
