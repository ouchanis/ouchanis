"""Approach #5 — Standard HFL (supervised, no DRL).

Defense framing: "does hierarchical fog aggregation help even when using a
simple supervised model?". Wraps
:func:`federated.orchestration.hfl_simulation.run_training_loop` with
``local_model='mlp'`` (or LSTM/GRU on request), no DRL components, two-tier
fog → cloud aggregation as in the architecture diagram.

Run from repo root:

    python federated/scripts/baselines/run_standard_hfl.py
    python federated/scripts/baselines/run_standard_hfl.py \
        --local-model lstm --rounds 5 --tag thesis
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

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
from federated.orchestration.hfl_simulation import run_training_loop


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Standard HFL (supervised, no DRL).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_cohort_args(p)
    p.add_argument(
        "--local-model",
        default="mlp",
        choices=["mlp", "lstm", "gru"],
        help="Supervised local trainer; FedAvg averages the full state_dict.",
    )
    p.add_argument(
        "--rounds",
        type=int,
        default=10,
        help=(
            "Federated rounds. 5 was the published default on the 8-client "
            "realistic cohort and gave macro F1 ~ 0.81; on the 5-client "
            "realistic_balanced cohort the same 5 rounds collapses to TN=0 "
            "(model predicts always-malicious) because each round averages "
            "fewer mixed-client gradients. 10 rounds restores convergence."
        ),
    )
    p.add_argument("--local-epochs", type=int, default=2)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--n-fogs", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=10)
    p.add_argument("--lstm-hidden-size", type=int, default=64)
    p.add_argument("--lstm-num-layers", type=int, default=1)
    p.add_argument("--device", default="auto")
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
    cohort = resolve_cohort(args)
    print(
        f"[standard_hfl] cohort = {cohort.cohort_summary['profile_breakdown']} "
        f"({cohort.cohort_summary['n_selected_clients']} clients) "
        f"local_model={args.local_model} rounds={args.rounds} device={device}",
        flush=True,
    )
    started = time.time()
    result = run_training_loop(
        mode=str(args.mode),
        min_flows=int(args.min_flows),
        n_fogs=int(args.n_fogs),
        max_clients=int(args.max_clients),
        local_epochs=int(args.local_epochs),
        rounds=int(args.rounds),
        learning_rate=float(args.learning_rate),
        batch_size=int(args.batch_size),
        device=device,
        seed=int(args.seed),
        aggregator="fedavg",
        prox_mu=0.0,
        availability_profile="none",
        min_active_clients=1,
        local_model=str(args.local_model),
        seq_len=int(args.seq_len),
        lstm_hidden_size=int(args.lstm_hidden_size),
        lstm_num_layers=int(args.lstm_num_layers),
        seq_grad_clip=0.0,
        cluster_strategy="none",
        one_class_to_mixed_ratio=float(args.one_class_to_mixed_ratio),
    )
    elapsed = time.time() - started
    summary = result["summary"]
    test_summary = summary["final_global_test_summary"]
    per_client = list(summary.get("final_global_test_metrics") or [])

    extra = {
        "training_loop_report_path": str(result["report_path"]),
        "rounds": int(args.rounds),
        "local_model": str(args.local_model),
        "device": device,
        "cluster_strategy": "none",
        "n_features": int(summary.get("global_feature_dim", 0)),
    }
    json_path, md_path = write_baseline_report(
        approach=f"Standard HFL ({args.local_model.upper()})",
        family=f"standard_hfl_{args.local_model.lower()}",
        args=args,
        cohort=cohort,
        summary=test_summary,
        per_client=per_client,
        extra=extra,
        elapsed_seconds=elapsed,
    )
    stamped_summary_print(f"standard_hfl_{args.local_model}", test_summary, elapsed)
    print(f"[standard_hfl] wrote {json_path.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"[standard_hfl] wrote {md_path.relative_to(PROJECT_ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
