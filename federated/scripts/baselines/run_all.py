"""Run every baseline approach back-to-back and aggregate the headline numbers.

This is a thin orchestrator over the six per-approach scripts in this folder.
Each approach writes its own JSON + Markdown report under
``reports/baselines/`` (so you can ship individual rows even if a later
approach fails); ``run_all.py`` then collects the per-approach JSONs into a
single ``reports/baselines/all_approaches_summary.{json,md}`` table that
mirrors the baseline-table screenshot row-for-row.

Run from repo root:

    python federated/scripts/baselines/run_all.py
    python federated/scripts/baselines/run_all.py --device auto --tag thesis

The orchestrator falls through individual approach failures: if e.g. SB3
isn't installed, the DRL rows will be marked as failed in the summary but
the RF / supervised HFL rows still run. Pass ``--only`` / ``--skip`` to
filter.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated.scripts.baselines._common import REPORTS_DIR  # noqa: E402

APPROACH_REGISTRY: Dict[str, Dict[str, Any]] = {
    "centralized_rf": {
        "approach": "Centralized Random Forest",
        "script": "federated/scripts/baselines/run_centralized_rf.py",
        "extra_args": [],
    },
    "centralized_drl": {
        "approach": "Centralized DRL (DQN)",
        "script": "federated/scripts/baselines/run_centralized_drl.py",
        "extra_args": ["--algos", "DQN"],
    },
    "local_only_drl": {
        "approach": "Local-only DRL (DQN)",
        "script": "federated/scripts/baselines/run_local_only_drl.py",
        "extra_args": ["--algo", "DQN"],
    },
    "fedavg_drl": {
        "approach": "FedAvg + DRL (DQN)",
        "script": "federated/scripts/baselines/run_fedavg_drl.py",
        "extra_args": ["--algo", "dqn"],
    },
    "standard_hfl": {
        "approach": "Standard HFL (MLP)",
        "script": "federated/scripts/baselines/run_standard_hfl.py",
        "extra_args": ["--local-model", "mlp"],
    },
    "hfl_drl": {
        "approach": "HFL + DRL (DQN, main approach)",
        "script": "federated/scripts/baselines/run_hfl_drl.py",
        "extra_args": ["--algo", "dqn"],
    },
}

DEFAULT_ORDER = [
    "centralized_rf",
    "standard_hfl",
    "centralized_drl",
    "local_only_drl",
    "fedavg_drl",
    "hfl_drl",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run every baseline approach and aggregate headlines.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--mode", default="realistic_balanced")
    p.add_argument("--max-clients", type=int, default=8)
    p.add_argument("--min-flows", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Run every selected approach once per seed. Writes a new summary file.",
    )
    p.add_argument(
        "--revision-protocol",
        action="store_true",
        help=(
            "Seeds 0,1,2,3,42, 30 federated rounds for both supervised and DRL, "
            "50,000 DRL environment steps per round, and one centralized step budget. "
            "Does not overwrite all_approaches_summary.json."
        ),
    )
    p.add_argument("--device", default="auto")
    p.add_argument("--one-class-to-mixed-ratio", type=float, default=1.5)
    p.add_argument("--tag", default="all")
    p.add_argument(
        "--only",
        nargs="+",
        default=None,
        choices=list(APPROACH_REGISTRY.keys()),
        help="Run only these approaches (default: run them all).",
    )
    p.add_argument(
        "--skip",
        nargs="+",
        default=None,
        choices=list(APPROACH_REGISTRY.keys()),
    )
    p.add_argument("--rf-n-estimators", type=int, default=300)
    p.add_argument("--drl-timesteps", type=int, default=20_000)
    p.add_argument("--drl-rounds", type=int, default=2)
    p.add_argument("--centralized-drl-timesteps", type=int, default=100_000)
    p.add_argument(
        "--hfl-rounds",
        type=int,
        default=10,
        help=(
            "Federated rounds for the supervised HFL baseline. Defaults to 10 "
            "because the realistic_balanced cohort has fewer mixed-client "
            "updates per round than the original 8-client realistic cohort: "
            "5 rounds is enough on 8 clients but collapses to TN=0 on 5 "
            "clients. 10 rounds restores convergence without changing the "
            "loss / lr / batch_size."
        ),
    )
    return p.parse_args()


def _approach_keys(args: argparse.Namespace) -> List[str]:
    keys = list(args.only or DEFAULT_ORDER)
    skip = set(args.skip or [])
    return [k for k in keys if k not in skip]


def _common_cohort_args(args: argparse.Namespace) -> List[str]:
    return [
        "--mode", str(args.mode),
        "--max-clients", str(int(args.max_clients)),
        "--min-flows", str(int(args.min_flows)),
        "--seed", str(int(args.seed)),
        "--one-class-to-mixed-ratio", str(float(args.one_class_to_mixed_ratio)),
        "--tag", str(args.tag),
    ]


def _per_approach_args(key: str, args: argparse.Namespace) -> List[str]:
    extra = list(APPROACH_REGISTRY[key]["extra_args"])
    if key == "centralized_rf":
        extra += ["--n-estimators", str(int(args.rf_n_estimators))]
    elif key == "centralized_drl":
        extra += [
            "--timesteps", str(int(args.centralized_drl_timesteps)),
            "--device", str(args.device),
        ]
    elif key == "local_only_drl":
        extra += [
            "--timesteps", str(int(args.drl_timesteps)),
            "--device", str(args.device),
        ]
    elif key == "fedavg_drl":
        extra += [
            "--rounds", str(int(args.drl_rounds)),
            "--drl-local-timesteps", str(int(args.drl_timesteps)),
            "--device", str(args.device),
        ]
        if getattr(args, "revision_protocol", False):
            extra.append("--log-round-counts")
            extra.append("--log-state-dependence")
    elif key == "standard_hfl":
        extra += [
            "--rounds", str(int(args.hfl_rounds)),
            "--device", str(args.device),
        ]
    elif key == "hfl_drl":
        extra += [
            "--rounds", str(int(args.drl_rounds)),
            "--drl-local-timesteps", str(int(args.drl_timesteps)),
            "--device", str(args.device),
        ]
        if getattr(args, "revision_protocol", False):
            extra.append("--log-state-dependence")
    return extra


def _latest_report(family_substr: str, tag: str, seed: int | None = None) -> Path | None:
    """Find the most recent JSON report for an approach family + tag."""
    candidates = sorted(
        REPORTS_DIR.glob(f"{family_substr}_*_{tag}_*.json"),
        key=lambda p: p.stat().st_mtime,
    )
    if seed is not None:
        marker = f"_seed{int(seed)}"
        candidates = [p for p in candidates if marker in p.stem]
    return candidates[-1] if candidates else None


def _format_metric(v: Any) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):.4f}"
    except Exception:
        return str(v)


def _write_aggregate(
    rows: List[Dict[str, Any]],
    failures: List[Dict[str, Any]],
    *,
    json_name: str = "all_approaches_summary.json",
    md_name: str = "all_approaches_summary.md",
) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / json_name
    md_path = REPORTS_DIR / md_name
    payload = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "rows": rows,
        "failures": failures,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines: List[str] = [
        "# Baseline matrix — all approaches",
        "",
        f"Generated: `{payload['generated_at']}`",
        "",
        (
            "Metrics are reported in three flavors: **micro** (pool every "
            "client's TP/TN/FP/FN, then derive the metric — the headline "
            "for cohorts with single-class clients), **macro** (per-client "
            "metric, then unweighted average), and **weighted** "
            "(per-client metric weighted by ``n_test_samples``)."
        ),
        "",
        "## Headline (micro-averaged)",
        "",
        (
            "| Approach | Micro F1 | Micro Acc | Micro Recall | Micro Spec. "
            "| Micro Bal. Acc. | Micro G-mean | Micro MCC | Micro Kappa "
            "| Micro DOR | TP | TN | FP | FN |"
        ),
        (
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        ),
    ]
    for r in rows:
        s = r.get("summary", {})
        lines.append(
            f"| {r.get('approach', '')} | "
            f"{_format_metric(s.get('micro_test_f1'))} | "
            f"{_format_metric(s.get('micro_test_accuracy'))} | "
            f"{_format_metric(s.get('micro_test_recall'))} | "
            f"{_format_metric(s.get('micro_test_specificity'))} | "
            f"{_format_metric(s.get('micro_test_balanced_accuracy'))} | "
            f"{_format_metric(s.get('micro_test_g_mean'))} | "
            f"{_format_metric(s.get('micro_test_mcc'))} | "
            f"{_format_metric(s.get('micro_test_cohen_kappa'))} | "
            f"{_format_metric(s.get('micro_test_diagnostic_odds_ratio'))} | "
            f"{int(s.get('total_tp', 0))} | {int(s.get('total_tn', 0))} | "
            f"{int(s.get('total_fp', 0))} | {int(s.get('total_fn', 0))} |"
        )

    lines.extend(
        [
            "",
            "## Per-aggregation full metric matrix",
            "",
            (
                "| Approach | Macro F1 | Macro Recall | Macro Spec. | Macro "
                "F2 | Macro G-mean | Macro MCC | Weighted F1 | Weighted "
                "Recall | Weighted Spec. | Source |"
            ),
            (
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
            ),
        ]
    )
    for r in rows:
        s = r.get("summary", {})
        lines.append(
            f"| {r.get('approach', '')} | "
            f"{_format_metric(s.get('macro_test_f1'))} | "
            f"{_format_metric(s.get('macro_test_recall'))} | "
            f"{_format_metric(s.get('macro_test_specificity'))} | "
            f"{_format_metric(s.get('macro_test_f2'))} | "
            f"{_format_metric(s.get('macro_test_g_mean'))} | "
            f"{_format_metric(s.get('macro_test_mcc'))} | "
            f"{_format_metric(s.get('weighted_test_f1'))} | "
            f"{_format_metric(s.get('weighted_test_recall'))} | "
            f"{_format_metric(s.get('weighted_test_specificity'))} | "
            f"`{r.get('report_path', '')}` |"
        )
    if failures:
        lines.extend(["", "## Failures", ""])
        for f in failures:
            lines.append(
                f"- `{f['key']}` (exit {f.get('exit_code', '?')}): "
                f"`{f['error']}` — log `{f.get('log_path', 'n/a')}` "
                f"— cmd `{f['cmd']}`"
            )
            tail = (f.get("tail") or "").rstrip()
            if tail:
                lines.append("")
                lines.append("  ```text")
                lines.extend(f"  {ln}" for ln in tail.splitlines()[-20:])
                lines.append("  ```")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path


def _apply_revision_schedule(args: argparse.Namespace) -> None:
    from federated.revision_protocol import (
        REVISION_CENTRAL_TIMESTEPS,
        REVISION_DRL_LOCAL_TIMESTEPS,
        REVISION_FED_ROUNDS,
        flag_passed,
    )

    if not args.revision_protocol:
        return
    if not flag_passed("--drl-rounds"):
        args.drl_rounds = REVISION_FED_ROUNDS
    if not flag_passed("--hfl-rounds"):
        args.hfl_rounds = REVISION_FED_ROUNDS
    if not flag_passed("--drl-timesteps"):
        args.drl_timesteps = REVISION_DRL_LOCAL_TIMESTEPS
    if not flag_passed("--centralized-drl-timesteps"):
        args.centralized_drl_timesteps = REVISION_CENTRAL_TIMESTEPS


def main() -> int:
    args = parse_args()
    from federated.revision_protocol import METRIC_KEYS, mean_ci95, resolve_seeds

    _apply_revision_schedule(args)
    seeds = resolve_seeds(args)
    separate_summary = bool(args.revision_protocol) or len(seeds) > 1
    keys = _approach_keys(args)
    rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    failure_log_dir = REPORTS_DIR / "failure_logs"
    failure_log_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        args.seed = int(seed)
        for idx, key in enumerate(keys, start=1):
            cfg = APPROACH_REGISTRY[key]
            cmd = (
                [sys.executable, str(PROJECT_ROOT / cfg["script"])]
                + _common_cohort_args(args)
                + _per_approach_args(key, args)
            )
            cmd_str = " ".join(shlex.quote(str(p)) for p in cmd)
            print(
                f"\n[run_all] seed={seed} {idx}/{len(keys)} {key}: {cmd_str}",
                flush=True,
            )
            started = time.time()
            log_path = failure_log_dir / (
                f"{key}_seed{seed}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.log"
            )
            with log_path.open("w", encoding="utf-8") as log_fh:
                log_fh.write(f"# cmd: {cmd_str}\n\n")
                log_fh.flush()
                try:
                    proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                    )
                    tail: List[str] = []
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        sys.stdout.write(line)
                        sys.stdout.flush()
                        log_fh.write(line)
                        tail.append(line)
                        if len(tail) > 400:
                            tail = tail[-400:]
                    rc = proc.wait()
                except Exception as exc:
                    rc = -1
                    tail = [f"orchestrator exception: {exc!r}\n"]
                    log_fh.write(tail[0])

            if rc != 0:
                tail_text = "".join(tail[-40:])
                print(f"[run_all] FAILED ({rc}): {key} (log: {log_path})", flush=True)
                failures.append(
                    {
                        "key": key,
                        "seed": int(seed),
                        "approach": cfg["approach"],
                        "cmd": cmd_str,
                        "exit_code": int(rc),
                        "log_path": str(log_path.relative_to(PROJECT_ROOT)),
                        "tail": tail_text,
                        "error": f"non-zero exit ({rc})",
                    }
                )
                continue
            elapsed = time.time() - started
            report = _latest_report(key, str(args.tag), seed=int(seed))
            if report is None:
                failures.append(
                    {
                        "key": key,
                        "seed": int(seed),
                        "approach": cfg["approach"],
                        "cmd": cmd_str,
                        "error": "no report file found after run",
                    }
                )
                continue
            try:
                payload = json.loads(report.read_text(encoding="utf-8"))
            except Exception as e:
                failures.append(
                    {
                        "key": key,
                        "seed": int(seed),
                        "approach": cfg["approach"],
                        "cmd": cmd_str,
                        "error": f"could not parse report: {e!r}",
                    }
                )
                continue
            rows.append(
                {
                    "key": key,
                    "seed": int(seed),
                    "approach": payload.get("approach") or cfg["approach"],
                    "family": payload.get("family") or key,
                    "summary": payload.get("summary") or {},
                    "per_client": payload.get("per_client") or [],
                    "true_negative_curve": (payload.get("true_negative_curve") or []),
                    "report_path": str(report.relative_to(PROJECT_ROOT)),
                    "elapsed_seconds": float(elapsed),
                }
            )
            if not separate_summary:
                _write_aggregate(rows, failures)

    if separate_summary:
        aggregate: Dict[str, Any] = {}
        for key in keys:
            group = [row for row in rows if row["key"] == key]
            aggregate[key] = {
                metric: mean_ci95(
                    [
                        float(row["summary"][metric])
                        for row in group
                        if row["summary"].get(metric) is not None
                    ]
                )
                for metric in METRIC_KEYS
            }
            aggregate[key]["true_negative_curves"] = [
                {"seed": row["seed"], "curve": row.get("true_negative_curve") or []}
                for row in group
            ]
        tag = args.tag or "revision"
        out = _write_aggregate(
            rows,
            failures,
            json_name=f"revision_run_all_{tag}_multiseed.json",
            md_name=f"revision_run_all_{tag}_multiseed.md",
        )
        interval_path = REPORTS_DIR / f"revision_run_all_{tag}_intervals.json"
        interval_path.write_text(
            json.dumps(
                {
                    "seeds": seeds,
                    "budget_note": (
                        "Supervised rows are in epochs. DRL rows are in "
                        "environment steps. Those units are not one budget."
                    ),
                    "drl_rounds": int(args.drl_rounds),
                    "hfl_rounds": int(args.hfl_rounds),
                    "drl_local_timesteps": int(args.drl_timesteps),
                    "centralized_drl_timesteps": int(args.centralized_drl_timesteps),
                    "aggregate": aggregate,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\n[run_all] wrote {interval_path.relative_to(PROJECT_ROOT)}", flush=True)
    else:
        out = _write_aggregate(rows, failures)
    print(f"\n[run_all] wrote {out.relative_to(PROJECT_ROOT)}", flush=True)
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
