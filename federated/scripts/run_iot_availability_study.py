"""Single-file driver for the IoT-availability thesis study (§3.2).

Runs three conditions on the **realistic** non-IID partition, each across all
``--seeds``, and writes ONE consolidated JSON + Markdown summary so that the
thesis numbers come from a single reproducible command:

    1. ``full_participation``      — FedAvg, all 8 clients online every round
    2. ``iot_floor_kK``            — IoT-realistic Bernoulli + min-K-active floor
    3. ``iot_pure_bernoulli``      — IoT-realistic Bernoulli, no floor (K=1)

The per-run JSONs still land under ``federated/reports/`` with the standard
names (so ``make_figures.py`` keeps working). The consolidated artifacts:

    reports/phase3/iot_availability_study.json
    reports/phase3/iot_availability_study.md

Example (defense-grade on a GPU notebook)::

    python federated/scripts/run_iot_availability_study.py \\
        --seeds 42 0 1 --rounds 50 --min-active-clients 4

FedProx (often helps under partial participation / non-IID)::

    python federated/scripts/run_iot_availability_study.py \\
        --aggregator fedprox --mu 0.01 --seeds 42 0 1 --rounds 50 --min-active-clients 4

Fast sanity check (CPU, ~30 s on a laptop)::

    python federated/scripts/run_iot_availability_study.py \\
        --seeds 42 --rounds 2 --min-active-clients 1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterator

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from federated.orchestration.hfl_simulation import run_training_loop
from federated.orchestration.iot_profiles import IOT_DEFAULT_MIN_ACTIVE_CLIENTS
from federated.scripts.run_hfl_training import resolve_device

DEFAULT_OUTPUT_DIR = Path(PROJECT_ROOT) / "reports" / "phase3"

# Held constant across all conditions for fair comparison. ``rounds`` and
# ``seed`` / ``availability_profile`` / ``min_active_clients`` come from CLI.
SHARED_HFL_KWARGS: dict[str, Any] = dict(
    min_flows=300,
    n_fogs=1,
    max_clients=8,
    local_epochs=2,
    learning_rate=1e-4,
    batch_size=128,
    min_pos=50,
    min_neg=50,
    semi_min_pos=10,
    semi_min_neg=10,
    aggregator="fedavg",
    prox_mu=0.0,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=[42, 0, 1],
        help="Seeds to repeat each condition with.",
    )
    p.add_argument(
        "--rounds",
        type=int,
        default=50,
        help="Federated rounds for every condition (same across full / IoT).",
    )
    p.add_argument(
        "--min-active-clients",
        type=int,
        default=IOT_DEFAULT_MIN_ACTIVE_CLIENTS,
        metavar="K",
        help="Minimum active clients per round for the iot_floor_k condition.",
    )
    p.add_argument(
        "--skip-pure-bernoulli",
        action="store_true",
        help="Skip the K=1 (no-floor) condition.",
    )
    p.add_argument("--device", default="auto", help="Torch device or 'auto'.")
    p.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Where to write iot_availability_study.{json,md}.",
    )
    p.add_argument(
        "--aggregator",
        choices=["fedavg", "fedprox"],
        default="fedavg",
        help="Federated optimizer; FedProx can reduce client drift when participation varies.",
    )
    p.add_argument(
        "--mu",
        type=float,
        default=0.01,
        metavar="MU",
        help="FedProx proximal weight (used only when --aggregator fedprox).",
    )
    p.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Client SGD learning rate (all conditions).",
    )
    p.add_argument(
        "--local-epochs",
        type=int,
        default=2,
        help="Local epochs per client per round.",
    )
    return p.parse_args()


def build_matrix(args: argparse.Namespace) -> Iterator[tuple[str, dict[str, Any]]]:
    """Yield ``(condition_label, run_kwargs)`` cells in run order."""
    floor_label = f"iot_floor_k{args.min_active_clients}"
    for seed in args.seeds:
        yield "full_participation", dict(
            seed=int(seed),
            availability_profile="none",
            min_active_clients=1,
            rounds=int(args.rounds),
        )
        yield floor_label, dict(
            seed=int(seed),
            availability_profile="iot_realistic",
            min_active_clients=int(args.min_active_clients),
            rounds=int(args.rounds),
        )
        if not args.skip_pure_bernoulli:
            yield "iot_pure_bernoulli", dict(
                seed=int(seed),
                availability_profile="iot_realistic",
                min_active_clients=1,
                rounds=int(args.rounds),
            )


def run_one(
    *,
    condition: str,
    seed: int,
    device: str,
    availability_profile: str,
    min_active_clients: int,
    rounds: int,
    hfl_kwargs: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.time()
    try:
        result = run_training_loop(
            mode="realistic",
            seed=seed,
            device=device,
            rounds=rounds,
            availability_profile=availability_profile,
            min_active_clients=min_active_clients,
            **hfl_kwargs,
        )
        elapsed = time.time() - t0
        ts = result["summary"]["final_global_test_summary"]
        return {
            "ok": True,
            "condition": condition,
            "seed": seed,
            "availability_profile": availability_profile,
            "min_active_clients": min_active_clients,
            "rounds": rounds,
            "aggregator": result["summary"].get("aggregator", hfl_kwargs.get("aggregator")),
            "prox_mu": float(result["summary"].get("prox_mu", hfl_kwargs.get("prox_mu", 0.0))),
            "macro_acc": float(ts["macro_test_accuracy"]),
            "macro_f1": float(ts["macro_test_f1"]),
            "weighted_acc": float(ts["weighted_test_accuracy"]),
            "weighted_f1": float(ts["weighted_test_f1"]),
            "elapsed_s": float(elapsed),
            "report_path": result["report_path"],
        }
    except Exception as exc:  # pragma: no cover - surfaced into JSON for triage
        return {
            "ok": False,
            "condition": condition,
            "seed": seed,
            "availability_profile": availability_profile,
            "min_active_clients": min_active_clients,
            "rounds": rounds,
            "aggregator": hfl_kwargs.get("aggregator", "fedavg"),
            "prox_mu": float(hfl_kwargs.get("prox_mu", 0.0)),
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_s": float(time.time() - t0),
        }


def aggregate(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_cond: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        if not r.get("ok"):
            continue
        by_cond.setdefault(r["condition"], []).append(r)

    rows: list[dict[str, Any]] = []
    for cond, rs in by_cond.items():
        macros = [r["macro_f1"] for r in rs]
        weights = [r["weighted_f1"] for r in rs]
        rows.append(
            {
                "condition": cond,
                "n_seeds": len(rs),
                "macro_f1_mean": mean(macros),
                "macro_f1_std": pstdev(macros) if len(macros) > 1 else 0.0,
                "weighted_f1_mean": mean(weights),
                "weighted_f1_std": pstdev(weights) if len(weights) > 1 else 0.0,
                "min_active_clients": rs[0]["min_active_clients"],
                "availability_profile": rs[0]["availability_profile"],
            }
        )
    rows.sort(key=lambda r: r["condition"])
    return rows


def write_outputs(
    *,
    output_dir: Path,
    args: argparse.Namespace,
    device: str,
    hfl_kwargs: dict[str, Any],
    results: list[dict[str, Any]],
    agg: list[dict[str, Any]],
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "config": {
            "seeds": list(args.seeds),
            "rounds": int(args.rounds),
            "min_active_clients": int(args.min_active_clients),
            "skip_pure_bernoulli": bool(args.skip_pure_bernoulli),
            "device": device,
            "hfl_kwargs": {k: v for k, v in hfl_kwargs.items()},
        },
        "n_runs": len(results),
        "n_ok": sum(1 for r in results if r.get("ok")),
        "n_failed": sum(1 for r in results if not r.get("ok")),
        "aggregated": agg,
        "runs": results,
    }
    json_path = output_dir / "iot_availability_study.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md: list[str] = []
    tag = "FedProx" if hfl_kwargs.get("aggregator") == "fedprox" else "FedAvg"
    md.append(f"# IoT availability study — HFL {tag} (realistic non-IID)\n")
    md.append(
        f"- Device: `{device}`  \n"
        f"- Aggregator: `{hfl_kwargs.get('aggregator', 'fedavg')}` "
        f"(mu={hfl_kwargs.get('prox_mu', 0.0)})  \n"
        f"- Learning rate: {hfl_kwargs.get('learning_rate')}  \n"
        f"- Local epochs: {hfl_kwargs.get('local_epochs')}  \n"
        f"- Seeds: {list(args.seeds)}  \n"
        f"- Rounds: {args.rounds}  \n"
        f"- IoT floor K: {args.min_active_clients}  \n"
        f"- Pure-Bernoulli condition: {'skipped' if args.skip_pure_bernoulli else 'included'}  \n"
        f"- Total runs: {payload['n_runs']} "
        f"(ok={payload['n_ok']}, failed={payload['n_failed']})\n"
    )

    md.append("## Aggregated (mean ± pstdev across seeds)\n")
    md.append("| Condition | Availability | K | n_seeds | Macro F1 | Weighted F1 |")
    md.append("|---|---|---:|---:|---:|---:|")
    for row in agg:
        md.append(
            f"| {row['condition']} "
            f"| {row['availability_profile']} "
            f"| {row['min_active_clients']} "
            f"| {row['n_seeds']} "
            f"| {row['macro_f1_mean']:.4f} ± {row['macro_f1_std']:.4f} "
            f"| {row['weighted_f1_mean']:.4f} ± {row['weighted_f1_std']:.4f} |"
        )

    md.append("\n## All runs\n")
    md.append(
        "| Condition | Seed | Rounds | K | Macro F1 | Weighted F1 | Elapsed (s) | OK |"
    )
    md.append("|---|---:|---:|---:|---:|---:|---:|---|")
    for r in results:
        if r.get("ok"):
            md.append(
                f"| {r['condition']} | {r['seed']} | {r['rounds']} | {r['min_active_clients']} "
                f"| {r['macro_f1']:.4f} | {r['weighted_f1']:.4f} "
                f"| {r['elapsed_s']:.1f} | yes |"
            )
        else:
            md.append(
                f"| {r['condition']} | {r['seed']} | {r['rounds']} | {r['min_active_clients']} "
                f"| — | — | {r['elapsed_s']:.1f} | no ({r.get('error', 'unknown')}) |"
            )

    md_path = output_dir / "iot_availability_study.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    return json_path, md_path


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)

    hfl_kwargs: dict[str, Any] = {
        **SHARED_HFL_KWARGS,
        "learning_rate": float(args.learning_rate),
        "local_epochs": int(args.local_epochs),
    }
    if args.aggregator == "fedprox":
        hfl_kwargs["aggregator"] = "fedprox"
        hfl_kwargs["prox_mu"] = float(args.mu)
        if hfl_kwargs["prox_mu"] <= 0.0:
            raise SystemExit("--aggregator fedprox requires --mu > 0")
    else:
        hfl_kwargs["aggregator"] = "fedavg"
        hfl_kwargs["prox_mu"] = 0.0

    matrix = list(build_matrix(args))
    print(
        f"\n=== IoT availability study: {len(matrix)} runs on device={device} "
        f"(aggregator={hfl_kwargs['aggregator']}, rounds={args.rounds}, "
        f"K={args.min_active_clients}, lr={args.learning_rate}, "
        f"seeds={list(args.seeds)}) ===\n",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    for i, (label, kwargs) in enumerate(matrix, 1):
        print(
            f"[{i:02d}/{len(matrix)}] {label:<22s} "
            f"seed={kwargs['seed']:<3d} rounds={kwargs['rounds']:<3d} "
            f"avail={kwargs['availability_profile']:<14s} "
            f"K={kwargs['min_active_clients']}",
            flush=True,
        )
        r = run_one(condition=label, device=device, hfl_kwargs=hfl_kwargs, **kwargs)
        results.append(r)
        if r.get("ok"):
            print(
                f"   -> macro_F1={r['macro_f1']:.4f}  "
                f"weighted_F1={r['weighted_f1']:.4f}  ({r['elapsed_s']:.1f}s)",
                flush=True,
            )
        else:
            print(f"   -> ERROR: {r['error']}  ({r['elapsed_s']:.1f}s)", flush=True)

        # Persist after every row so a killed Kaggle kernel still leaves all
        # completed rows on disk.
        write_outputs(
            output_dir=output_dir,
            args=args,
            device=device,
            hfl_kwargs=hfl_kwargs,
            results=results,
            agg=aggregate(results),
        )

    agg = aggregate(results)
    json_path, md_path = write_outputs(
        output_dir=output_dir,
        args=args,
        device=device,
        hfl_kwargs=hfl_kwargs,
        results=results,
        agg=agg,
    )

    print("\n=== Done ===")
    print(f"JSON: {json_path}")
    print(f"MD:   {md_path}")


if __name__ == "__main__":
    main()
