"""Aggregate finished jobs of a campaign into one results file.

Reads only the copies the runner made under ``<campaign>/outputs/<job>/``,
so it works on a campaign folder restored from OneDrive on another
machine. Partial campaigns are fine: every statistic records how many
seeds it is built from.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from federated.revision_protocol import mean_ci95

# Pooled ("micro") metrics are the safety headline; macro/weighted are kept
# for the older tables.
SUMMARY_METRICS: tuple[str, ...] = (
    "micro_test_f1",
    "micro_test_accuracy",
    "micro_test_precision",
    "micro_test_recall",
    "micro_test_specificity",
    "micro_test_fpr",
    "micro_test_balanced_accuracy",
    "micro_test_mcc",
    "macro_test_f1",
    "macro_test_accuracy",
    "weighted_test_f1",
    "weighted_test_accuracy",
    "total_tp",
    "total_tn",
    "total_fp",
    "total_fn",
    "weighted_observe_action_rate",
)


# ------------------------------------------------------------------ helpers


def _load(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _num(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def metrics_from_counts(tp: float, tn: float, fp: float, fn: float) -> Dict[str, Optional[float]]:
    """Same definitions as federated.drl_gateway.evaluate.classification_metrics_from_counts."""

    def div(a: float, b: float) -> Optional[float]:
        return float(a) / float(b) if b else None

    n = tp + tn + fp + fn
    precision = div(tp, tp + fp)
    recall = div(tp, tp + fn)
    specificity = div(tn, tn + fp)
    f1 = (
        div(2 * precision * recall, precision + recall)
        if precision is not None and recall is not None
        else None
    )
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / denom) if denom else None
    return {
        "micro_test_accuracy": div(tp + tn, n),
        "micro_test_precision": precision,
        "micro_test_recall": recall,
        "micro_test_specificity": specificity,
        "micro_test_fpr": div(fp, fp + tn),
        "micro_test_f1": f1,
        "micro_test_balanced_accuracy": (
            (recall + specificity) / 2.0 if recall is not None and specificity is not None else None
        ),
        "micro_test_mcc": mcc,
        "total_tp": tp,
        "total_tn": tn,
        "total_fp": fp,
        "total_fn": fn,
    }


def stats(values: Iterable[Any]) -> Dict[str, Any]:
    return mean_ci95([v for v in (_num(x) for x in values) if v is not None])


def aggregate_summaries(records: Sequence[Mapping[str, Any]], keys: Sequence[str] = SUMMARY_METRICS) -> Dict[str, Any]:
    """``records`` carry ``seed`` and ``summary``; returns mean and 95% t interval per key."""
    return {key: stats(rec["summary"].get(key) for rec in records) for key in keys}


def curve_stats(curves: Sequence[Sequence[Mapping[str, Any]]], value_fn) -> List[Dict[str, Any]]:
    """Per-round mean and interval across seeds. ``value_fn(point)`` gives one value or None."""
    by_round: Dict[int, List[float]] = defaultdict(list)
    for curve in curves:
        for point in curve or []:
            value = value_fn(point)
            if value is not None and math.isfinite(value):
                by_round[int(point["round_idx"])].append(float(value))
    return [{"round_idx": r, **mean_ci95(by_round[r])} for r in sorted(by_round)]


def _spec_from_counts(point: Mapping[str, Any]) -> Optional[float]:
    tn, fp = float(point.get("tn", 0)), float(point.get("fp", 0))
    return tn / (tn + fp) if (tn + fp) else None


def _training_loop_report(job_dir: Path) -> Optional[Dict[str, Any]]:
    candidates = sorted(job_dir.glob("training_loop_*.json"))
    return _load(candidates[-1]) if candidates else None


# ------------------------------------------------------------------ groups


def collect_central_nb(jobs: Sequence[Dict[str, Any]], out_dir: Path) -> Dict[str, Any]:
    per_algo: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for job in jobs:
        job_dir = out_dir / job["id"]
        files = sorted(job_dir.glob("drl_test_metrics_notebook_*.json"))
        payload = _load(files[-1]) if files else None
        if not payload:
            continue
        algo = job["meta"]["algo"]
        metrics = (payload.get("metrics") or {}).get(algo)
        if not metrics:
            continue
        actions = metrics.get("action_distribution") or {}
        n_steps = float(metrics.get("n_eval_steps") or sum(float(v) for v in actions.values()) or 0)
        guard = metrics.get("guard_counts") or {}
        per_algo[algo].append(
            {
                "seed": job["seed"],
                "summary": {
                    "accuracy": metrics.get("accuracy"),
                    "precision": metrics.get("precision"),
                    "recall": metrics.get("recall"),
                    "f1": metrics.get("f1"),
                    "fpr": metrics.get("fpr"),
                    "specificity": (1.0 - float(metrics["fpr"])) if _num(metrics.get("fpr")) is not None else None,
                    "defer_rate": (float(actions.get("2", 0)) / n_steps) if n_steps else None,
                    "post_guard_defer_share": guard.get("learned_observe_share_of_executed_observe"),
                    "n_classifications": metrics.get("n_classifications"),
                },
                "confusion": metrics.get("confusion_matrix"),
            }
        )
    keys = ("accuracy", "precision", "recall", "f1", "fpr", "specificity", "defer_rate", "post_guard_defer_share")
    return {
        algo: {
            "seeds": sorted(r["seed"] for r in rows),
            "metrics": aggregate_summaries(rows, keys),
            "records": rows,
        }
        for algo, rows in per_algo.items()
    }


def collect_run_all(jobs: Sequence[Dict[str, Any]], out_dir: Path) -> Dict[str, Any]:
    per_key: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for job in jobs:
        job_dir = out_dir / job["id"]
        reports = [p for p in job_dir.glob("*.json") if not p.name.startswith("training_loop_")]
        payload = _load(sorted(reports)[-1]) if reports else None
        if not payload:
            continue
        per_key[job["meta"]["approach"]].append(
            {
                "seed": job["seed"],
                "summary": payload.get("summary") or {},
                "per_client": [
                    {k: row.get(k) for k in ("client_id", "tp", "fn", "tn", "fp", "n_test_samples")}
                    for row in (payload.get("per_client") or [])
                ],
                "profiles": {
                    cid: (prof or {}).get("profile")
                    for cid, prof in (payload.get("selected_client_profiles") or {}).items()
                },
                "true_negative_curve": payload.get("true_negative_curve") or [],
                "state_dependence_curve": payload.get("state_dependence_curve") or [],
                "elapsed_seconds": payload.get("elapsed_seconds"),
            }
        )
    out: Dict[str, Any] = {}
    for key, rows in per_key.items():
        entry: Dict[str, Any] = {
            "seeds": sorted(r["seed"] for r in rows),
            "metrics": aggregate_summaries(rows),
            "per_client_mean": _per_client_mean(rows),
            "records": rows,
        }
        tn_curves = [r["true_negative_curve"] for r in rows if r["true_negative_curve"]]
        if tn_curves:
            entry["round_specificity"] = curve_stats(tn_curves, _spec_from_counts)
            entry["round_true_negatives"] = curve_stats(tn_curves, lambda p: _num(p.get("tn")))
        sd_curves = [r["state_dependence_curve"] for r in rows if r["state_dependence_curve"]]
        if sd_curves:
            entry["round_state_dependence_single"] = curve_stats(sd_curves, lambda p: _num(p.get("single_class_mean")))
            entry["round_state_dependence_mixed"] = curve_stats(sd_curves, lambda p: _num(p.get("mixed_mean")))
        out[key] = entry
    return out


def _per_client_mean(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    acc: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    profiles: Dict[str, Any] = {}
    for row in rows:
        profiles.update(row.get("profiles") or {})
        for client in row.get("per_client") or []:
            cid = str(client.get("client_id"))
            for k in ("tp", "fn", "tn", "fp"):
                value = _num(client.get(k))
                if value is not None:
                    acc[cid][k].append(value)
    return [
        {
            "client_id": cid,
            "profile": profiles.get(cid),
            "n_seeds": max((len(v) for v in acc[cid].values()), default=0),
            **{k: (sum(acc[cid][k]) / len(acc[cid][k]) if acc[cid][k] else None) for k in ("tp", "fn", "tn", "fp")},
        }
        for cid in sorted(acc)
    ]


def collect_kappa(jobs: Sequence[Dict[str, Any]], out_dir: Path, cohorts: Mapping[str, Any]) -> Dict[str, Any]:
    from federated.drl_gateway.state_dependence import state_dependence_curve
    from federated.revision_protocol import true_negative_curve
    from federated.skew import smallest_kappa_at_zero_specificity

    rows: List[Dict[str, Any]] = []
    cells: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    l0_plain_tn: List[Any] = []
    l0_plain_sd: List[Any] = []
    for job in jobs:
        job_dir = out_dir / job["id"]
        schedule = _load(job_dir / f"revision_kappa_schedule_{job['tag']}.json")
        if not schedule or not (schedule.get("training") or {}).get("rows"):
            continue
        row = dict(schedule["training"]["rows"][0])
        report = _training_loop_report(job_dir) or {}
        summary = report.get("final_global_test_summary") or {}
        row["report_file"] = Path(str(row.pop("report_path", ""))).name
        rows.append(row)
        level, arm = int(job["meta"]["level"]), str(job["meta"]["arm"])
        cells[f"{level}|{arm}"].append({"seed": job["seed"], "summary": summary, "kappa": row.get("kappa")})
        if level == 0 and arm == "plain_fedavg" and report.get("round_logs"):
            l0_plain_tn.append(true_negative_curve(report["round_logs"]))
            l0_plain_sd.append(state_dependence_curve(report["round_logs"]))
    out_cells = {}
    for key, recs in cells.items():
        level, arm = key.split("|")
        out_cells[key] = {
            "level": int(level),
            "arm": arm,
            "kappa": _num(recs[0].get("kappa")),
            "seeds": sorted(r["seed"] for r in recs),
            "metrics": aggregate_summaries(recs),
        }
    arms = sorted({row["arm"] for row in rows})
    thresholds = {arm: smallest_kappa_at_zero_specificity([r for r in rows if r["arm"] == arm]) for arm in arms}
    result: Dict[str, Any] = {
        "levels": cohorts.get("kappa_levels", []),
        "cells": out_cells,
        "rows": rows,
        "thresholds": {
            arm: {"smallest_kappa_specificity_zero": t.get("smallest_kappa_specificity_zero")}
            for arm, t in thresholds.items()
        },
    }
    tn_curves = [c for c in l0_plain_tn if c]
    if tn_curves:
        result["r8_round_specificity"] = curve_stats(tn_curves, _spec_from_counts)
        result["r8_round_true_negatives"] = curve_stats(tn_curves, lambda p: _num(p.get("tn")))
    sd_curves = [c for c in l0_plain_sd if c]
    if sd_curves:
        result["r8_state_dependence_single"] = curve_stats(sd_curves, lambda p: _num(p.get("single_class_mean")))
        result["r8_state_dependence_mixed"] = curve_stats(sd_curves, lambda p: _num(p.get("mixed_mean")))
    return result


def collect_fedprox(jobs: Sequence[Dict[str, Any]], out_dir: Path, run_all: Mapping[str, Any]) -> Dict[str, Any]:
    from federated.skew import smallest_kappa_at_zero_specificity

    per_mu: Dict[float, List[Dict[str, Any]]] = defaultdict(list)
    rows: List[Dict[str, Any]] = []
    for job in jobs:
        job_dir = out_dir / job["id"]
        schedule = _load(job_dir / f"revision_fedprox_drl_schedule_{job['tag']}.json")
        if not schedule or not (schedule.get("training") or {}).get("rows"):
            continue
        row = dict(schedule["training"]["rows"][0])
        row["report_file"] = Path(str(row.pop("report_path", ""))).name
        rows.append(row)
        report = _training_loop_report(job_dir) or {}
        per_mu[float(job["meta"]["mu"])].append(
            {"seed": job["seed"], "summary": report.get("final_global_test_summary") or {}}
        )
    result: Dict[str, Any] = {
        "mus": {
            repr(mu): {"mu": mu, "seeds": sorted(r["seed"] for r in recs), "metrics": aggregate_summaries(recs)}
            for mu, recs in sorted(per_mu.items())
        },
        "rows": rows,
        "zero_specificity_by_mu": {
            repr(mu): smallest_kappa_at_zero_specificity(
                [r for r in rows if float(r["prox_mu"]) == mu]
            ).get("smallest_kappa_specificity_zero")
            for mu in sorted(per_mu)
        },
    }
    reference = run_all.get("fedavg_drl")
    if reference:
        result["reference_mu0"] = {
            "mu": 0.0,
            "source": "run_all fedavg_drl (same cohort, same budget)",
            "seeds": reference["seeds"],
            "metrics": reference["metrics"],
        }
    return result


def collect_fog(jobs: Sequence[Dict[str, Any]], out_dir: Path) -> Dict[str, Any]:
    from federated.fog_control import aggregate_claims

    per_seed: List[Dict[str, Any]] = []
    pooled_records: List[Dict[str, Any]] = []
    cloud_records: List[Dict[str, Any]] = []
    for job in jobs:
        job_dir = out_dir / job["id"]
        payload = _load(job_dir / f"revision_fog_controls_{job['tag']}.json")
        training = (payload or {}).get("training") or {}
        if not training.get("per_seed"):
            continue
        seed_row = dict(training["per_seed"][0])
        seed_row["cloud_report"] = Path(str(seed_row.get("cloud_report", ""))).name
        per_seed.append(seed_row)
        totals = {k: 0.0 for k in ("tp", "tn", "fp", "fn")}
        for fog in seed_row.get("per_fog") or []:
            for k in totals:
                totals[k] += float((fog.get("counts") or {}).get(k, 0))
        pooled_records.append(
            {"seed": job["seed"], "summary": metrics_from_counts(totals["tp"], totals["tn"], totals["fp"], totals["fn"])}
        )
        report = _training_loop_report(job_dir) or {}
        cloud_records.append({"seed": job["seed"], "summary": report.get("final_global_test_summary") or {}})
    return {
        "per_seed": per_seed,
        "seeds": sorted(r["seed"] for r in pooled_records),
        "fog_pooled_metrics": aggregate_summaries(pooled_records),
        "cloud_metrics": aggregate_summaries(cloud_records),
        "mean_fog_specificity": stats((r.get("gap") or {}).get("mean_fog_specificity") for r in per_seed),
        "cloud_specificity": stats(r.get("cloud_specificity") for r in per_seed),
        "gap": stats((r.get("gap") or {}).get("gap") for r in per_seed),
        "hierarchical_claim": aggregate_claims([r.get("hierarchical_claim", "unmeasured") for r in per_seed]),
    }


def collect_supervised(jobs: Sequence[Dict[str, Any]], out_dir: Path) -> Dict[str, Any]:
    per_cfg: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    n_clients: Dict[str, int] = {}
    for job in jobs:
        report = _training_loop_report(out_dir / job["id"])
        if not report:
            continue
        cfg = job["meta"]["config"]
        n_clients[cfg] = int(report.get("n_selected_clients") or 0)
        per_cfg[cfg].append({"seed": job["seed"], "summary": report.get("final_global_test_summary") or {}})
    return {
        cfg: {
            "seeds": sorted(r["seed"] for r in recs),
            "n_clients": n_clients.get(cfg),
            "metrics": aggregate_summaries(recs),
        }
        for cfg, recs in per_cfg.items()
    }


# ------------------------------------------------------------------ driver


def collect(campaign_dir: Path, jobs: Sequence[Dict[str, Any]], states: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    out_dir = campaign_dir / "outputs"
    settings = _load(campaign_dir / "campaign.json") or {}
    cohorts = settings.get("cohorts") or {}
    done = [job for job in jobs if (states.get(job["id"]) or {}).get("status") == "done"]
    by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for job in done:
        by_group[job["group"]].append(job)
    results: Dict[str, Any] = {
        "campaign": settings.get("settings", {}).get("campaign"),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "settings": settings.get("settings"),
        "cohorts": cohorts,
        "progress": {
            "done": len(done),
            "total": len(jobs),
            "by_group": {
                group: {
                    "done": len(by_group.get(group, [])),
                    "total": sum(1 for j in jobs if j["group"] == group),
                }
                for group in sorted({j["group"] for j in jobs})
            },
        },
    }
    results["central_nb"] = collect_central_nb(by_group.get("central_nb", []), out_dir)
    results["run_all"] = collect_run_all(by_group.get("run_all", []), out_dir)
    results["kappa"] = collect_kappa(by_group.get("kappa", []), out_dir, cohorts)
    results["fedprox"] = collect_fedprox(by_group.get("fedprox", []), out_dir, results["run_all"])
    results["fog"] = collect_fog(by_group.get("fog", []), out_dir)
    results["supervised"] = collect_supervised(by_group.get("supervised", []), out_dir)
    return results


def write_results(campaign_dir: Path, results: Mapping[str, Any]) -> Path:
    path = campaign_dir / "summary" / "results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)
    return path
