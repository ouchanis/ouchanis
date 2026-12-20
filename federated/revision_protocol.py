"""Shared revision protocol for the multi-seed reruns.

The submitted tables used seed 42 and, for centralized DRL, unequal step
budgets. This module names the replacement schedule. It does not train
anything, and it does not write the seed-42 artifact files.

Supervised budgets are epochs. DRL budgets are environment steps. Callers
must keep that distinction in the report instead of calling them one budget.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

# Reviewer 2 asked for at least 3-5 seeds and intervals.
REVISION_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 42)

# Every revised federated comparison uses this window.
REVISION_WINDOW: int = 10

# The submitted federated DRL headline used 3 rounds, and the longest
# published schedule was 20. Both were rejected as too short for a
# convergence or collapse claim.
REVISION_FED_ROUNDS: int = 30

# Local DRL budget per client per round, in environment steps.
# Matches the submitted headline step count, now repeated across seeds
# and the longer round schedule.
REVISION_DRL_LOCAL_TIMESTEPS: int = 50_000

# One centralized step budget for DQN, A2C, and PPO. The submitted file
# trained DQN for 1_000_000 and A2C/PPO for 750_000.
REVISION_CENTRAL_TIMESTEPS: int = 1_000_000

# Two-sided 95% Student-t critical values, indexed by degrees of freedom.
_T_975: Dict[int, float] = {
    1: 12.7062047364,
    2: 4.30265272991,
    3: 3.18244630528,
    4: 2.7764451052,
    5: 2.57058183661,
    6: 2.44691184879,
    7: 2.36462425159,
    8: 2.30600413503,
    9: 2.26215716274,
    10: 2.22813885199,
    20: 2.08596344727,
    30: 2.0422724563,
}


def student_t_975(df: int) -> float:
    """Critical value for a two-sided 95% interval with ``df`` degrees of freedom."""
    if df in _T_975:
        return _T_975[df]
    # Normal approximation is enough once df is past the tabulated range.
    if df > 30:
        return 1.95996398454
    raise ValueError(f"No 95% t critical value tabulated for df={df}.")


def mean_ci95(values: Sequence[float]) -> Dict[str, Any]:
    """Mean and a 95% t interval. ``values`` are returned unchanged.

    With fewer than two finite numbers the interval is omitted. A t interval
    on a handful of reinforcement-learning seeds is what the review asked
    for; the raw list is part of the result so the interval is not the only
    record.
    """
    cleaned = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(cleaned)
    if n == 0:
        return {"n": 0, "mean": None, "std": None, "ci95_low": None, "ci95_high": None, "values": []}
    mean = sum(cleaned) / n
    if n < 2:
        return {
            "n": n,
            "mean": mean,
            "std": None,
            "ci95_low": None,
            "ci95_high": None,
            "values": cleaned,
        }
    var = sum((v - mean) ** 2 for v in cleaned) / (n - 1)
    std = math.sqrt(var)
    half = student_t_975(n - 1) * std / math.sqrt(n)
    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci95_low": mean - half,
        "ci95_high": mean + half,
        "values": cleaned,
    }


def flag_passed(name: str, argv: Sequence[str] | None = None) -> bool:
    """True when ``name`` (for example ``--rounds``) was given on the command line."""
    args = list(sys.argv[1:] if argv is None else argv)
    prefix = name + "="
    return any(token == name or token.startswith(prefix) for token in args)


def resolve_seeds(args: Any) -> List[int]:
    """Seed list for one invocation.

    ``--seeds`` wins. Otherwise ``--revision-protocol`` uses
    :data:`REVISION_SEEDS`. A plain run keeps the single ``--seed``.
    """
    explicit = getattr(args, "seeds", None)
    if explicit:
        return [int(s) for s in explicit]
    if getattr(args, "revision_protocol", False):
        return list(REVISION_SEEDS)
    return [int(getattr(args, "seed", 42))]


def apply_federated_revision(args: Any, *, plain_fedavg: bool, argv: Sequence[str] | None = None) -> None:
    """Fill revision defaults without overriding flags the user set.

    ``plain_fedavg`` turns on the per-round true-negative curve. That curve
    is the collapse diagnostic, and it is recorded for the averaged policy
    with clustering and augmentation off.
    """
    if not getattr(args, "revision_protocol", False):
        return
    window = int(getattr(args, "drl_window_size", REVISION_WINDOW))
    if window != REVISION_WINDOW:
        raise SystemExit(
            f"The revision protocol uses window {REVISION_WINDOW}; "
            f"got --drl-window-size {window}."
        )
    if not flag_passed("--rounds", argv):
        args.rounds = REVISION_FED_ROUNDS
    if not flag_passed("--drl-local-timesteps", argv):
        args.drl_local_timesteps = REVISION_DRL_LOCAL_TIMESTEPS
    if plain_fedavg and not flag_passed("--no-round-counts", argv):
        args.log_round_counts = True
    if not flag_passed("--no-state-dependence", argv):
        args.log_state_dependence = True


def apply_central_revision(args: Any, argv: Sequence[str] | None = None) -> None:
    """One step budget and the revision seeds for the centralized runner.

    Does nothing unless ``--revision-protocol`` is set. Never points output
    at ``drl_test_metrics.json``.
    """
    if not getattr(args, "revision_protocol", False):
        return
    if int(getattr(args, "window", REVISION_WINDOW)) != REVISION_WINDOW:
        raise SystemExit(
            f"The revision protocol uses window {REVISION_WINDOW}; "
            f"got --window {args.window}."
        )
    if not flag_passed("--seeds", argv):
        args.seeds = list(REVISION_SEEDS)
    if not flag_passed("--timesteps", argv):
        shared = REVISION_CENTRAL_TIMESTEPS
        args.timesteps = shared
        args.dqn_timesteps = shared
        args.ppo_timesteps = shared
        args.a2c_timesteps = shared


def pooled_counts(rows: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    """Sum per-client TP/TN/FP/FN. Keys on the rows are lowercase."""
    totals = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    for row in rows:
        for key in totals:
            totals[key] += int(row.get(key, 0) or 0)
    totals["n_decisions"] = totals["tp"] + totals["tn"] + totals["fp"] + totals["fn"]
    return totals


def true_negative_curve(round_logs: Sequence[Mapping[str, Any]]) -> List[Dict[str, int]]:
    """Pooled true negatives after each round that recorded test counts.

    Rounds without ``pooled_test_counts`` are omitted. An empty list means
    the run did not evaluate the averaged policy between rounds.
    """
    curve: List[Dict[str, int]] = []
    for row in round_logs:
        counts = row.get("pooled_test_counts")
        if not isinstance(counts, Mapping):
            continue
        curve.append(
            {
                "round_idx": int(row.get("round_idx", len(curve) + 1)),
                "tp": int(counts.get("tp", 0)),
                "tn": int(counts.get("tn", 0)),
                "fp": int(counts.get("fp", 0)),
                "fn": int(counts.get("fn", 0)),
                "n_decisions": int(counts.get("n_decisions", 0)),
            }
        )
    return curve


def summarize_records(records: Sequence[Mapping[str, Any]], metric_keys: Sequence[str]) -> Dict[str, Any]:
    """Mean, 95% t interval, and the raw values of each metric across seeds."""
    out: Dict[str, Any] = {}
    for key in metric_keys:
        values = []
        for record in records:
            summary = record.get("summary") or {}
            if key in summary and summary[key] is not None:
                values.append(float(summary[key]))
        out[key] = mean_ci95(values)
    out["safety_headline"] = list(SAFETY_METRIC_KEYS)
    out["macro_test_f1_role"] = "not_safety_headline"
    out["macro_test_f1_note"] = MACRO_F1_NOTE
    out["per_client_confusion_by_seed"] = [
        {
            "seed": int(record["seed"]) if record.get("seed") is not None else None,
            "clients": per_client_confusion(record.get("per_client") or []),
        }
        for record in records
    ]
    curves = [record.get("true_negative_curve") or [] for record in records]
    out["true_negative_curves"] = [
        {"seed": int(record["seed"]), "curve": record.get("true_negative_curve") or []}
        for record in records
    ]
    out["any_true_negative_curve"] = any(len(c) > 0 for c in curves)
    return out


def budget_block(
    *,
    unit: str,
    rounds: int | None = None,
    local_amount: int | None = None,
    note: str,
) -> Dict[str, Any]:
    """Describe a budget without pretending epochs and environment steps match."""
    return {
        "unit": unit,
        "rounds": rounds,
        "local_amount": local_amount,
        "note": note,
    }


def write_multiseed_summary(path: Path, payload: Mapping[str, Any]) -> Path:
    """Write a new summary file. Callers choose a path that is not a seed-42 artifact."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


# Pooled counts. These are the safety headline on a single-class cohort.
# Macro F1 is recorded beside them and is not this headline: an undefined
# per-class score on a single-class client is coerced to zero.
SAFETY_METRIC_KEYS: tuple[str, ...] = (
    "micro_test_specificity",
    "micro_test_recall",
    "micro_test_balanced_accuracy",
    "micro_test_f1",
    "micro_test_mcc",
)

MACRO_F1_KEY = "macro_test_f1"
MACRO_F1_NOTE = (
    "Macro F1 is the unweighted mean of per-client F1. On a single-class "
    "client an undefined per-class score is coerced to zero, so this average "
    "is not the safety headline."
)

METRIC_KEYS: tuple[str, ...] = (
    "total_tn",
    "total_tp",
    "total_fp",
    "total_fn",
    *SAFETY_METRIC_KEYS,
    MACRO_F1_KEY,
)


def per_client_confusion(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """TP/TN/FP/FN for each client. These counts are not averaged away."""
    out: List[Dict[str, Any]] = []
    for row in rows:
        out.append(
            {
                "client_id": row.get("client_id"),
                "tp": int(row.get("tp", 0) or 0),
                "tn": int(row.get("tn", 0) or 0),
                "fp": int(row.get("fp", 0) or 0),
                "fn": int(row.get("fn", 0) or 0),
            }
        )
    return out


def safety_block(
    summary: Mapping[str, Any],
    per_client: Sequence[Mapping[str, Any]] | None = None,
) -> Dict[str, Any]:
    """The five pooled safety metrics, the macro-F1 label, and per-client counts."""
    block: Dict[str, Any] = {key: summary.get(key) for key in SAFETY_METRIC_KEYS}
    block[MACRO_F1_KEY] = summary.get(MACRO_F1_KEY)
    block["macro_test_f1_role"] = "not_safety_headline"
    block["macro_test_f1_note"] = MACRO_F1_NOTE
    block["per_client_confusion"] = per_client_confusion(per_client or [])
    return block
