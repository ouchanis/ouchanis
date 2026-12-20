"""Shared helpers for the per-approach baseline scripts.

This module concentrates the bits every baseline script needs (dataset
loading, cohort selection that respects the new ``realistic_balanced`` mode,
JSON/Markdown report writing) so individual scripts stay small and the
on-disk report format is consistent across approaches. The selection
contract is identical to ``federated.orchestration.hfl_simulation`` and
``federated.scripts.run_client_traffic_stats``, so per-approach reports
align row-for-row with the federated training reports under
``federated/reports/``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated.client.partition import (  # noqa: E402
    load_clean_dataframe,
    partition_by_src_ip,
)
from federated.drl_gateway.evaluate import (  # noqa: E402
    COUNTS_METRIC_KEYS,
    classification_metrics_from_counts,
)
from federated.revision_protocol import SAFETY_METRIC_KEYS, safety_block  # noqa: E402
from federated.orchestration.hfl_simulation import (  # noqa: E402
    describe_selected_clients,
    select_useful_clients,
)

# Threshold-free metrics derived from probabilistic outputs (RF only at
# the moment — DRL agents emit discrete actions, so these stay NaN there).
PROBABILISTIC_METRIC_KEYS = ("roc_auc", "average_precision")

REPORTS_DIR = PROJECT_ROOT / "reports" / "baselines"


@dataclass
class ResolvedCohort:
    """The selected cohort plus enough metadata to reproduce the run."""

    selected_client_ids: List[str]
    selected_clients: Dict[str, pd.DataFrame]
    profiles: Dict[str, Dict[str, Any]]
    feature_cols: List[str]
    cohort_summary: Dict[str, Any]


def add_cohort_args(p: argparse.ArgumentParser) -> None:
    """Add the cohort-selection CLI flags shared by every baseline script."""
    p.add_argument(
        "--mode",
        default="realistic_balanced",
        choices=["controlled", "semi_controlled", "realistic", "realistic_balanced"],
        help=(
            "Cohort selection mode. ``realistic_balanced`` is the new default: "
            "it caps single-class clients at ``one_class_to_mixed_ratio * n_mixed`` "
            "so federated DRL has enough mixed-client signal to avoid the "
            "always-classify-malicious collapse on this dataset."
        ),
    )
    p.add_argument("--max-clients", type=int, default=8)
    p.add_argument("--min-flows", type=int, default=300)
    p.add_argument("--min-pos", type=int, default=50)
    p.add_argument("--min-neg", type=int, default=50)
    p.add_argument("--semi-min-pos", type=int, default=10)
    p.add_argument("--semi-min-neg", type=int, default=10)
    p.add_argument(
        "--one-class-to-mixed-ratio",
        type=float,
        default=1.5,
        help=(
            "Only consumed by ``--mode realistic_balanced``. Caps single-class "
            "clients at ceil(ratio * n_mixed_kept). 0.0 drops one-class "
            "clients entirely; 1.5 (default) keeps the cohort behaviorally "
            "close to the original realistic top-8 cohort while preserving "
            "non-degenerate mixed-client signal for FedAvg."
        ),
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--tag",
        default="",
        help="Free-form suffix appended to the report filename.",
    )


def resolve_cohort(args: argparse.Namespace) -> ResolvedCohort:
    """Run partition → ``select_useful_clients`` → describe; cache feature cols."""
    df = load_clean_dataframe()
    all_clients = partition_by_src_ip(df, min_flows=int(args.min_flows))
    if not all_clients:
        raise SystemExit(
            "No clients available after partitioning. Try lowering --min-flows."
        )
    selected_client_ids = select_useful_clients(
        all_clients,
        max_clients=int(args.max_clients),
        mode=str(args.mode),
        min_pos=int(args.min_pos),
        min_neg=int(args.min_neg),
        semi_min_pos=int(args.semi_min_pos),
        semi_min_neg=int(args.semi_min_neg),
        one_class_to_mixed_ratio=float(args.one_class_to_mixed_ratio),
    )
    if not selected_client_ids:
        raise SystemExit(
            f"No clients selected under mode={args.mode!r} with --max-clients="
            f"{args.max_clients} --min-flows={args.min_flows}."
        )
    selected_clients = {cid: all_clients[cid] for cid in selected_client_ids}
    profiles = describe_selected_clients(all_clients, selected_client_ids)

    from federated.drl_gateway.prep import resolve_feature_columns

    feature_cols = list(resolve_feature_columns(selected_clients))

    n_pos = int(sum(int(p["pos_count"]) for p in profiles.values()))
    n_neg = int(sum(int(p["neg_count"]) for p in profiles.values()))
    cohort_summary = {
        "selection_mode": str(args.mode),
        "one_class_to_mixed_ratio": float(args.one_class_to_mixed_ratio),
        "n_partitioned_devices": len(all_clients),
        "n_selected_clients": len(selected_client_ids),
        "selected_client_ids": list(selected_client_ids),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "cohort_malicious_rate": float(n_pos) / float(max(n_pos + n_neg, 1)),
        "profile_breakdown": _profile_breakdown(profiles),
        "n_feature_cols": len(feature_cols),
    }
    return ResolvedCohort(
        selected_client_ids=list(selected_client_ids),
        selected_clients=selected_clients,
        profiles=profiles,
        feature_cols=feature_cols,
        cohort_summary=cohort_summary,
    )


def _profile_breakdown(profiles: Dict[str, Dict[str, Any]]) -> Dict[str, int]:
    out: Dict[str, int] = {"mixed": 0, "malicious_only": 0, "benign_only": 0}
    for p in profiles.values():
        out[str(p.get("profile", "mixed"))] = out.get(str(p.get("profile", "mixed")), 0) + 1
    return out


def counts_from_y(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    yt = np.asarray(y_true).astype(int)
    yp = np.asarray(y_pred).astype(int)
    return {
        "TP": int(((yt == 1) & (yp == 1)).sum()),
        "TN": int(((yt == 0) & (yp == 0)).sum()),
        "FP": int(((yt == 0) & (yp == 1)).sum()),
        "FN": int(((yt == 1) & (yp == 0)).sum()),
    }


def aggregate_per_client_metrics(
    rows: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute macro / weighted / micro summaries across per-client metric rows.

    ``rows`` is a list of dicts; each dict must have at minimum
    ``n_test_samples`` plus the per-metric keys. Counts (TP/TN/FP/FN) are
    summed across rows and re-fed into
    :func:`classification_metrics_from_counts` to derive the micro view.
    """
    out: Dict[str, Any] = {}
    if not rows:
        return out
    weights = [float(r.get("n_test_samples", 1) or 1) for r in rows]
    weight_total = float(sum(weights))

    metric_keys = COUNTS_METRIC_KEYS + PROBABILISTIC_METRIC_KEYS
    for key in metric_keys:
        vals = [
            (float(r.get(f"test_{key}", float("nan"))), float(r.get("n_test_samples", 1) or 1))
            for r in rows
            if np.isfinite(float(r.get(f"test_{key}", float("nan"))))
        ]
        if not vals:
            continue
        out[f"macro_test_{key}"] = float(sum(v for v, _w in vals) / len(vals))
        out[f"weighted_test_{key}"] = float(
            sum(v * w for v, w in vals) / max(sum(w for _v, w in vals), 1.0)
        )

    counts_total = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
    for r in rows:
        counts_total["TP"] += int(r.get("tp", 0))
        counts_total["TN"] += int(r.get("tn", 0))
        counts_total["FP"] += int(r.get("fp", 0))
        counts_total["FN"] += int(r.get("fn", 0))
    out["total_tp"] = counts_total["TP"]
    out["total_tn"] = counts_total["TN"]
    out["total_fp"] = counts_total["FP"]
    out["total_fn"] = counts_total["FN"]
    micro = classification_metrics_from_counts(counts_total)
    for k, v in micro.items():
        if isinstance(v, (int, float)) and np.isfinite(float(v)):
            out[f"micro_test_{k}"] = float(v)

    if weight_total > 0:
        for opt_key in (
            "observe_action_rate",
            "mean_observe_before_decision",
            "mean_episode_reward",
        ):
            vals = [
                (float(r.get(opt_key, 0.0)), float(r.get("n_test_samples", 1) or 1))
                for r in rows
                if opt_key in r
            ]
            if vals:
                out[f"macro_{opt_key}"] = float(
                    sum(v for v, _w in vals) / max(len(vals), 1)
                )
                out[f"weighted_{opt_key}"] = float(
                    sum(v * w for v, w in vals) / max(sum(w for _v, w in vals), 1.0)
                )
    return out


def write_baseline_report(
    *,
    approach: str,
    family: str,
    args: argparse.Namespace,
    cohort: ResolvedCohort,
    summary: Dict[str, Any],
    per_client: List[Dict[str, Any]],
    extra: Dict[str, Any] | None = None,
    elapsed_seconds: float | None = None,
) -> Tuple[Path, Path]:
    """Persist a per-approach JSON + Markdown report under ``reports/baselines/``."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    tag = f"_{args.tag}" if getattr(args, "tag", "") else ""
    suffix = (
        f"{family}_{run_id}{tag}_{args.mode}"
        f"_c{int(args.max_clients)}_mf{int(args.min_flows)}_seed{int(args.seed)}"
    )
    payload = {
        "approach": approach,
        "family": family,
        "args": vars(args),
        "cohort_summary": cohort.cohort_summary,
        "selected_client_profiles": cohort.profiles,
        "elapsed_seconds": (
            float(elapsed_seconds) if elapsed_seconds is not None else None
        ),
        "summary": summary,
        "per_client": per_client,
        "safety": safety_block(summary, per_client),
        **(extra or {}),
    }
    json_path = REPORTS_DIR / f"{suffix}.json"
    md_path = REPORTS_DIR / f"{suffix}.md"
    json_path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    md_path.write_text(_render_markdown(payload), encoding="utf-8")
    return json_path, md_path


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def _fmt(value: Any) -> str:
    if value is None:
        return "—"
    try:
        v = float(value)
    except Exception:
        return str(value)
    if not np.isfinite(v):
        return "—"
    return f"{v:.4f}"


def _render_markdown(payload: Dict[str, Any]) -> str:
    cohort = payload.get("cohort_summary", {})
    summary = payload.get("summary", {})
    per_client = payload.get("per_client", []) or []
    args = payload.get("args", {})
    lines: List[str] = []
    lines.append(f"# {payload['approach']}")
    lines.append("")
    lines.append(f"- Family: `{payload['family']}`")
    lines.append(f"- Mode: `{cohort.get('selection_mode', args.get('mode'))}`")
    lines.append(
        f"- one_class_to_mixed_ratio: `{cohort.get('one_class_to_mixed_ratio', args.get('one_class_to_mixed_ratio'))}`"
    )
    lines.append(f"- max_clients: `{args.get('max_clients')}` · min_flows: `{args.get('min_flows')}` · seed: `{args.get('seed')}`")
    lines.append(f"- n_selected_clients: `{cohort.get('n_selected_clients')}` · profile: `{cohort.get('profile_breakdown')}`")
    lines.append(
        f"- cohort_malicious_rate: `{cohort.get('cohort_malicious_rate'):.4f}`"
        if isinstance(cohort.get("cohort_malicious_rate"), (int, float))
        else f"- cohort_malicious_rate: `{cohort.get('cohort_malicious_rate')}`"
    )
    if payload.get("elapsed_seconds") is not None:
        lines.append(f"- elapsed_seconds: `{payload['elapsed_seconds']:.1f}`")
    lines.append("")
    safety = payload.get("safety") or safety_block(summary, per_client)
    lines.append("## Safety headline")
    lines.append("")
    lines.append(
        "Pooled over accepted decisions. Macro F1 is listed after these "
        "five and is not the safety headline."
    )
    lines.append("")
    lines.append("| Metric | Pooled |")
    lines.append("|---|---:|")
    safety_labels = {
        "micro_test_specificity": "Specificity",
        "micro_test_recall": "Recall",
        "micro_test_balanced_accuracy": "Balanced accuracy",
        "micro_test_f1": "Micro-F1",
        "micro_test_mcc": "Matthews correlation",
    }
    for key in SAFETY_METRIC_KEYS:
        lines.append(f"| {safety_labels[key]} | {_fmt(safety.get(key))} |")
    lines.append(f"| Macro F1 (not the safety headline) | {_fmt(safety.get('macro_test_f1'))} |")
    lines.append("")
    lines.append(str(safety.get("macro_test_f1_note") or ""))
    lines.append("")
    lines.append("## Final summary")
    lines.append("")
    lines.append("| Metric | Macro | Weighted | Micro |")
    lines.append("|---|---:|---:|---:|")
    metric_table: List[Tuple[str, str]] = [
        # Headline classification quality
        ("test_accuracy", "Accuracy"),
        ("test_error_rate", "Error rate"),
        ("test_precision", "Precision (PPV)"),
        ("test_recall", "Recall (sensitivity / TPR)"),
        ("test_specificity", "Specificity (TNR)"),
        ("test_npv", "NPV"),
        ("test_fpr", "FPR (false-alarm rate among neg)"),
        ("test_fnr", "FNR (miss-rate)"),
        # F-beta family
        ("test_f1", "F1"),
        ("test_f2", "F2 (recall-weighted)"),
        ("test_f0_5", "F0.5 (precision-weighted)"),
        # Imbalanced-classification headlines
        ("test_balanced_accuracy", "Balanced accuracy"),
        ("test_g_mean", "G-mean (sqrt(rec*spec))"),
        ("test_fowlkes_mallows", "Fowlkes-Mallows"),
        ("test_threat_score", "Threat score (CSI/Jaccard)"),
        # Information-theoretic / agreement
        ("test_informedness", "Informedness (Youden's J)"),
        ("test_markedness", "Markedness"),
        ("test_mcc", "MCC"),
        ("test_cohen_kappa", "Cohen's kappa"),
        # Sample-prevalence ratios
        ("test_prevalence", "Prevalence (P(actual=mal))"),
        ("test_detection_rate", "Detection rate (TP/N)"),
        ("test_false_alarm_rate", "False alarm rate (FP/N)"),
        ("test_detection_prevalence", "Detection prevalence (pred=mal/N)"),
        # Diagnostic / likelihood
        ("test_diagnostic_odds_ratio", "DOR"),
        ("test_likelihood_ratio_pos", "LR+"),
        ("test_likelihood_ratio_neg", "LR-"),
        # Probabilistic (RF only)
        ("test_roc_auc", "ROC AUC"),
        ("test_average_precision", "Average precision"),
    ]
    for key, label in metric_table:
        macro_v = summary.get(f"macro_{key}")
        weighted_v = summary.get(f"weighted_{key}")
        micro_v = summary.get(f"micro_{key}")
        if macro_v is None and weighted_v is None and micro_v is None:
            continue
        lines.append(f"| {label} | {_fmt(macro_v)} | {_fmt(weighted_v)} | {_fmt(micro_v)} |")
    lines.append("")
    lines.append(
        "Confusion totals: "
        f"TP=`{summary.get('total_tp', 0)}` "
        f"TN=`{summary.get('total_tn', 0)}` "
        f"FP=`{summary.get('total_fp', 0)}` "
        f"FN=`{summary.get('total_fn', 0)}`"
    )
    lines.append("")
    if per_client:
        lines.append("## Per-client breakdown")
        lines.append("")
        lines.append(
            "| client_id | profile | n_test | accuracy | precision | recall | "
            "specificity | f1 | f2 | balanced_acc | g_mean | mcc | kappa | "
            "TP | TN | FP | FN |"
        )
        lines.append(
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )
        profiles = payload.get("selected_client_profiles", {}) or {}
        for r in per_client:
            cid = r.get("client_id", "")
            prof = str((profiles.get(cid) or {}).get("profile", ""))
            lines.append(
                f"| {cid} | {prof} | {int(r.get('n_test_samples', 0))} | "
                f"{_fmt(r.get('test_accuracy'))} | "
                f"{_fmt(r.get('test_precision'))} | "
                f"{_fmt(r.get('test_recall'))} | "
                f"{_fmt(r.get('test_specificity'))} | "
                f"{_fmt(r.get('test_f1'))} | "
                f"{_fmt(r.get('test_f2'))} | "
                f"{_fmt(r.get('test_balanced_accuracy'))} | "
                f"{_fmt(r.get('test_g_mean'))} | "
                f"{_fmt(r.get('test_mcc'))} | "
                f"{_fmt(r.get('test_cohen_kappa'))} | "
                f"{int(r.get('tp', 0))} | {int(r.get('tn', 0))} | "
                f"{int(r.get('fp', 0))} | {int(r.get('fn', 0))} |"
            )
        lines.append("")
    return "\n".join(lines)


def stamped_summary_print(approach: str, summary: Dict[str, Any], elapsed: float) -> None:
    """Echo the headline numbers so a killed kernel still leaves them in the log."""
    print("=" * 78, flush=True)
    print(f"[{approach}] elapsed={elapsed:.1f}s", flush=True)
    for label, prefix in (
        ("macro   ", "macro_test_"),
        ("weighted", "weighted_test_"),
        ("micro   ", "micro_test_"),
    ):
        print(
            f"  {label} acc={_fmt(summary.get(prefix + 'accuracy'))} "
            f"prec={_fmt(summary.get(prefix + 'precision'))} "
            f"rec={_fmt(summary.get(prefix + 'recall'))} "
            f"spec={_fmt(summary.get(prefix + 'specificity'))} "
            f"f1={_fmt(summary.get(prefix + 'f1'))} "
            f"f2={_fmt(summary.get(prefix + 'f2'))} "
            f"bal={_fmt(summary.get(prefix + 'balanced_accuracy'))}",
            flush=True,
        )
        print(
            f"  {' ' * len(label)} g_mean={_fmt(summary.get(prefix + 'g_mean'))} "
            f"mcc={_fmt(summary.get(prefix + 'mcc'))} "
            f"kappa={_fmt(summary.get(prefix + 'cohen_kappa'))} "
            f"informed={_fmt(summary.get(prefix + 'informedness'))} "
            f"thr={_fmt(summary.get(prefix + 'threat_score'))}",
            flush=True,
        )
    print(
        f"  conf     tp={int(summary.get('total_tp', 0))} "
        f"tn={int(summary.get('total_tn', 0))} "
        f"fp={int(summary.get('total_fp', 0))} "
        f"fn={int(summary.get('total_fn', 0))} "
        f"prev={_fmt(summary.get('micro_test_prevalence'))} "
        f"det_rate={_fmt(summary.get('micro_test_detection_rate'))} "
        f"far={_fmt(summary.get('micro_test_false_alarm_rate'))}",
        flush=True,
    )
    print("=" * 78, flush=True)


# --- Re-exported names for convenience (keeps individual scripts terse) ---
__all__ = [
    "PROJECT_ROOT",
    "REPORTS_DIR",
    "ResolvedCohort",
    "add_cohort_args",
    "resolve_cohort",
    "counts_from_y",
    "aggregate_per_client_metrics",
    "write_baseline_report",
    "stamped_summary_print",
    "time",
]
