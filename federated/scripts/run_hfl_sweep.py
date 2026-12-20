"""Phase 2 HFL FedProx sweep — runs the full thesis ablation in one shot.

What this script does
---------------------
1.  (Optional) FedAvg coverage on all three partition modes
    (controlled, semi_controlled, realistic) with seed=42 — populates the
    "Phase 2 main table" in the thesis.
2.  FedAvg vs FedProx ablation on the realistic non-IID partition,
    cross-product over (seeds, mu values), each run reproducible thanks to
    the global seeding added in ``hfl_simulation._set_global_seeds``.

It calls the existing in-process training loop (no subprocess overhead),
collects the final global-test metrics from each run, and writes:

* ``reports/phase2/fedprox_sweep_summary.json`` — full structured results.
* ``reports/phase2/fedprox_sweep_summary.md``   — human-readable tables
  (per-run + mean/std across seeds), ready to paste into the thesis.

The original per-run JSON reports remain in ``federated/reports/`` and are
referenced by ``report_path`` in the consolidated JSON.

Usage
-----
Default thesis sweep (with mode coverage, all 5 mu values, 3 seeds)::

    python federated/scripts/run_hfl_sweep.py

Quick single-seed sanity sweep::

    python federated/scripts/run_hfl_sweep.py --seeds 42

Custom mu list (e.g. only the bracket that mattered)::

    python federated/scripts/run_hfl_sweep.py --mus 0.01 0.1 --seeds 42 0 1

Skip mode coverage (just the FedProx ablation)::

    python federated/scripts/run_hfl_sweep.py --no-mode-coverage

Append IoT-style partial-participation runs (FedAvg, realistic, one row per
``--seeds`` value, deduped). Those runs use **20** federated rounds (same default
as ``run_hfl_training.py`` for ``iot_realistic`` when ``--rounds`` is omitted),
not the sweep's usual **5** for FedProx rows::

    python federated/scripts/run_hfl_sweep.py --iot-availability-ablation
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from statistics import mean, pstdev

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from federated.orchestration.hfl_simulation import run_training_loop
from federated.orchestration.iot_profiles import IOT_REALISTIC_DEFAULT_ROUNDS
from federated.scripts.run_hfl_training import resolve_device


DEFAULT_MODES = ["realistic"]
DEFAULT_MUS = [0.001, 0.01, 0.1, 1.0]
DEFAULT_SEEDS = [42, 0, 1]

# Same hyperparameters as the canonical ``run_hfl_training`` runner so the
# sweep is directly comparable to the existing reports.
DEFAULT_HFL_KWARGS = dict(
    min_flows=300,
    n_fogs=1,
    max_clients=8,
    local_epochs=2,
    rounds=5,
    learning_rate=1e-4,
    batch_size=128,
    min_pos=50,
    min_neg=50,
    semi_min_pos=10,
    semi_min_neg=10,
)

OUTPUT_DIR = Path(PROJECT_ROOT) / "reports" / "phase2"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--modes",
        nargs="+",
        default=DEFAULT_MODES,
        choices=["controlled", "semi_controlled", "realistic"],
        help="Partition modes to ablate over. Default: realistic.",
    )
    p.add_argument(
        "--mus",
        nargs="+",
        type=float,
        default=DEFAULT_MUS,
        help="FedProx mu values to test.",
    )
    p.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
        help="Seeds to repeat each (mode, mu) configuration with.",
    )
    p.add_argument("--device", default="auto", help="Torch device or 'auto'.")
    p.add_argument(
        "--no-mode-coverage",
        action="store_true",
        help="Skip the FedAvg-only run on controlled/semi_controlled/realistic.",
    )
    p.add_argument(
        "--output-dir",
        default=str(OUTPUT_DIR),
        help="Where to write fedprox_sweep_summary.{json,md}.",
    )
    p.add_argument(
        "--iot-availability-ablation",
        action="store_true",
        help="Add FedAvg runs on realistic mode with --availability-profile=iot_realistic "
        "for each --seed (deduped vs identical FedAvg keys).",
    )
    return p.parse_args()


def run_one(
    *,
    mode: str,
    aggregator: str,
    prox_mu: float,
    seed: int,
    device: str,
    availability_profile: str = "none",
) -> dict:
    """Run one HFL training and return a flat metrics dict."""
    t0 = time.time()
    try:
        hfl_kw = dict(DEFAULT_HFL_KWARGS)
        if availability_profile == "iot_realistic":
            hfl_kw["rounds"] = IOT_REALISTIC_DEFAULT_ROUNDS
        result = run_training_loop(
            mode=mode,
            aggregator=aggregator,
            prox_mu=prox_mu,
            seed=seed,
            device=device,
            availability_profile=availability_profile,
            **hfl_kw,
        )
        elapsed = time.time() - t0
        summary = result["summary"]
        ts = summary["final_global_test_summary"]
        return {
            "ok": True,
            "mode": mode,
            "aggregator": aggregator,
            "mu": float(prox_mu),
            "seed": int(seed),
            "availability_profile": availability_profile,
            "macro_acc": float(ts["macro_test_accuracy"]),
            "macro_f1": float(ts["macro_test_f1"]),
            "weighted_acc": float(ts["weighted_test_accuracy"]),
            "weighted_f1": float(ts["weighted_test_f1"]),
            "elapsed_s": float(elapsed),
            "report_path": result["report_path"],
        }
    except Exception as exc:  # pragma: no cover - bubble up a structured error
        return {
            "ok": False,
            "mode": mode,
            "aggregator": aggregator,
            "mu": float(prox_mu),
            "seed": int(seed),
            "availability_profile": availability_profile,
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_s": float(time.time() - t0),
        }


def build_run_matrix(args: argparse.Namespace) -> list[dict]:
    """Return the flat list of runs (group, mode, aggregator, mu, seed).

    Deduplicates exact ``(mode, aggregator, mu, seed)`` repeats so that, e.g.,
    a FedAvg run on ``realistic`` with seed=42 from the mode-coverage block
    is not duplicated when the ablation also uses seed=42 on ``realistic``.
    The first time a key is seen wins; subsequent identical specs are dropped.
    """
    matrix: list[dict] = []
    seen: set[tuple] = set()

    def _add(spec: dict) -> None:
        ap = spec.get("availability_profile", "none")
        key = (spec["mode"], spec["aggregator"], spec["mu"], spec["seed"], ap)
        if key in seen:
            return
        seen.add(key)
        matrix.append(spec)

    if not args.no_mode_coverage:
        for mode in ("controlled", "semi_controlled", "realistic"):
            _add(
                {
                    "group": "fedavg-mode-coverage",
                    "mode": mode,
                    "aggregator": "fedavg",
                    "mu": 0.0,
                    "seed": 42,
                    "availability_profile": "none",
                }
            )

    for mode in args.modes:
        for seed in args.seeds:
            _add(
                {
                    "group": "fedavg-ablation",
                    "mode": mode,
                    "aggregator": "fedavg",
                    "mu": 0.0,
                    "seed": int(seed),
                    "availability_profile": "none",
                }
            )
            for mu in args.mus:
                _add(
                    {
                        "group": "fedprox-ablation",
                        "mode": mode,
                        "aggregator": "fedprox",
                        "mu": float(mu),
                        "seed": int(seed),
                        "availability_profile": "none",
                    }
                )
    if args.iot_availability_ablation:
        for seed in args.seeds:
            _add(
                {
                    "group": "iot-availability",
                    "mode": "realistic",
                    "aggregator": "fedavg",
                    "mu": 0.0,
                    "seed": int(seed),
                    "availability_profile": "iot_realistic",
                }
            )
    return matrix


def write_outputs(
    *,
    output_dir: Path,
    args: argparse.Namespace,
    device: str,
    results: list[dict],
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "config": {
            "modes": list(args.modes),
            "mus": list(args.mus),
            "seeds": list(args.seeds),
            "device": device,
            "no_mode_coverage": bool(args.no_mode_coverage),
            "iot_availability_ablation": bool(args.iot_availability_ablation),
            "hfl_defaults": DEFAULT_HFL_KWARGS,
        },
        "n_runs": len(results),
        "n_ok": sum(1 for r in results if r.get("ok")),
        "n_failed": sum(1 for r in results if not r.get("ok")),
        "runs": results,
    }
    json_path = output_dir / "fedprox_sweep_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Aggregate by (mode, aggregator, mu) across seeds.
    by_key: dict[tuple, list[dict]] = {}
    for r in results:
        if not r.get("ok"):
            continue
        key = (r["mode"], r["aggregator"], r["mu"], r.get("availability_profile", "none"))
        by_key.setdefault(key, []).append(r)

    md: list[str] = []
    md.append("# Phase 2 — HFL FedProx sweep summary\n")
    md.append(
        f"- Device: `{device}`  \n"
        f"- Modes: {args.modes}  \n"
        f"- mu grid: {args.mus}  \n"
        f"- Seeds: {args.seeds}  \n"
        f"- IoT availability ablation: {bool(args.iot_availability_ablation)}  \n"
        f"- Total runs: {len(results)} "
        f"(ok={payload['n_ok']}, failed={payload['n_failed']})\n"
    )

    md.append("## Aggregated (mean ± std across seeds)\n")
    md.append(
        "| Mode | Aggregator | mu | availability | n_seeds "
        "| Macro F1 mean | Macro F1 std "
        "| Weighted F1 mean | Weighted F1 std |"
    )
    md.append(
        "|------|------------|---:|-------------|--------:"
        "|--------------:|------------:"
        "|----------------:|----------------:|"
    )
    for (mode, agg, mu, ap), rs in sorted(by_key.items()):
        m_f1s = [r["macro_f1"] for r in rs]
        w_f1s = [r["weighted_f1"] for r in rs]
        m_mean = mean(m_f1s)
        m_std = pstdev(m_f1s) if len(m_f1s) > 1 else 0.0
        w_mean = mean(w_f1s)
        w_std = pstdev(w_f1s) if len(w_f1s) > 1 else 0.0
        md.append(
            f"| {mode} | {agg} | {mu:g} | {ap} | {len(rs)} "
            f"| {m_mean:.4f} | {m_std:.4f} "
            f"| {w_mean:.4f} | {w_std:.4f} |"
        )

    md.append("\n## All runs\n")
    md.append(
        "| Mode | Aggregator | mu | Avail | Seed "
        "| Macro Acc | Macro F1 | Weighted Acc | Weighted F1 "
        "| Elapsed (s) | OK |"
    )
    md.append(
        "|------|------------|---:|------|-----:"
        "|----------:|---------:|-------------:|------------:"
        "|------------:|---:|"
    )
    for r in results:
        ap = r.get("availability_profile", "none")
        if r.get("ok"):
            md.append(
                f"| {r['mode']} | {r['aggregator']} | {r['mu']:g} | {ap} | {r['seed']} "
                f"| {r['macro_acc']:.4f} | {r['macro_f1']:.4f} "
                f"| {r['weighted_acc']:.4f} | {r['weighted_f1']:.4f} "
                f"| {r['elapsed_s']:.1f} | yes |"
            )
        else:
            md.append(
                f"| {r['mode']} | {r['aggregator']} | {r['mu']:g} | {ap} | {r['seed']} "
                f"| — | — | — | — | {r['elapsed_s']:.1f} | "
                f"no ({r.get('error', 'unknown')}) |"
            )

    md_path = output_dir / "fedprox_sweep_summary.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    return json_path, md_path


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    output_dir = Path(args.output_dir)

    matrix = build_run_matrix(args)
    print(f"\n=== HFL sweep: {len(matrix)} runs on device={device} ===\n", flush=True)

    results: list[dict] = []
    for i, spec in enumerate(matrix, 1):
        ap = spec.get("availability_profile", "none")
        label = (
            f"[{i:02d}/{len(matrix)}] {spec['group']:<22s} "
            f"mode={spec['mode']:<15s} "
            f"agg={spec['aggregator']:<7s} "
            f"mu={spec['mu']:<6g} seed={spec['seed']} avail={ap}"
        )
        print(label, flush=True)

        r = run_one(
            mode=spec["mode"],
            aggregator=spec["aggregator"],
            prox_mu=spec["mu"],
            seed=spec["seed"],
            device=device,
            availability_profile=ap,
        )
        r["group"] = spec["group"]
        results.append(r)

        if r["ok"]:
            print(
                f"   -> macro_F1={r['macro_f1']:.4f}  "
                f"weighted_F1={r['weighted_f1']:.4f}  "
                f"({r['elapsed_s']:.1f}s)",
                flush=True,
            )
        else:
            print(f"   -> ERROR: {r['error']}  ({r['elapsed_s']:.1f}s)", flush=True)

        # Persist after every run so a killed Kaggle kernel still leaves all
        # completed rows on disk (the sweep is 6-12 runs of 5-10 min each;
        # losing everything at run N-1 is what this guards against).
        write_outputs(
            output_dir=output_dir,
            args=args,
            device=device,
            results=results,
        )

    json_path, md_path = write_outputs(
        output_dir=output_dir,
        args=args,
        device=device,
        results=results,
    )

    print("\n=== Sweep complete ===")
    print(f"JSON: {json_path}")
    print(f"MD:   {md_path}")
    print(
        "Per-run reports: see federated/reports/training_loop_*.json "
        "(FedAvg/FedProx: latest seed overwrites the same filename; "
        "IoT availability runs use distinct names "
        "`training_loop_*_avail_iot_seed<seed>_r<rounds>.json`.)"
    )


if __name__ == "__main__":
    main()
