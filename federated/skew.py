"""Single-class sample share, and a collapse schedule on a fixed client pool.

kappa is the fraction of rows that sit on clients whose labels are all one
class. Raising it by changing the M1 cap also changes who is in the cohort,
so the schedule never does that. The client ids stay fixed. Mixed clients
are collapsed to their majority label from smallest to largest, and kappa
is recomputed after each collapse.

Dirichlet concentration is the usual federated heterogeneity knob. It is
not this threshold: Proposition 1 depends on single-class mass.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence

import pandas as pd


def _counts(frame: pd.DataFrame) -> tuple[int, int, int]:
    labels = frame["label"].astype(int)
    total = int(len(labels))
    positive = int(labels.sum())
    return total, positive, total - positive


def client_profile(frame: pd.DataFrame) -> str:
    total, positive, negative = _counts(frame)
    if total == 0 or positive == 0:
        return "benign_only"
    if negative == 0:
        return "malicious_only"
    return "mixed"


def cohort_kappa(frames: Mapping[str, pd.DataFrame]) -> Dict[str, Any]:
    """Share of rows on single-class clients. Empty input has no kappa."""
    n = 0
    n_single = 0
    clients: Dict[str, Dict[str, Any]] = {}
    for client_id, frame in frames.items():
        total, positive, negative = _counts(frame)
        profile = client_profile(frame)
        single = profile != "mixed"
        n += total
        if single:
            n_single += total
        clients[str(client_id)] = {
            "n": total,
            "n_positive": positive,
            "n_negative": negative,
            "profile": profile,
            "single_class": single,
        }
    return {
        "kappa": (float(n_single) / float(n)) if n else None,
        "n": n,
        "n_single_class": n_single,
        "clients": clients,
    }


def collapse_to_majority(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy ``frame`` with every label set to the majority class.

    A tie collapses to malicious (1). A client that is already single-class
    is unchanged in content, still copied so the caller can mutate safely.
    """
    out = frame.copy()
    total, positive, negative = _counts(out)
    if total == 0 or positive == 0 or negative == 0:
        return out
    out["label"] = 1 if positive >= negative else 0
    return out


def mixed_collapse_order(frames: Mapping[str, pd.DataFrame]) -> List[str]:
    """Mixed client ids, smallest first, then by id.

    Smallest-first makes the early kappa steps the small ones. The large
    mixed client, when there is one, is the last step rather than the first.
    """
    mixed: List[tuple[int, str]] = []
    for client_id, frame in frames.items():
        if client_profile(frame) == "mixed":
            mixed.append((len(frame), str(client_id)))
    mixed.sort(key=lambda item: (item[0], item[1]))
    return [client_id for _, client_id in mixed]


def collapse_schedule(frames: Mapping[str, pd.DataFrame]) -> List[Dict[str, Any]]:
    """One level per prefix of the mixed-client collapse order, including none.

    Every level contains the same client ids. Only labels change.
    """
    order = mixed_collapse_order(frames)
    levels: List[Dict[str, Any]] = []
    for n_collapsed in range(len(order) + 1):
        collapsed_ids = order[:n_collapsed]
        collapsed = {
            client_id: collapse_to_majority(frame) if client_id in collapsed_ids else frame
            for client_id, frame in frames.items()
        }
        stats = cohort_kappa(collapsed)
        levels.append(
            {
                "n_collapsed": n_collapsed,
                "collapsed_client_ids": list(collapsed_ids),
                "client_ids": list(frames.keys()),
                "kappa": stats["kappa"],
                "n": stats["n"],
                "n_single_class": stats["n_single_class"],
                "profiles": {
                    client_id: row["profile"] for client_id, row in stats["clients"].items()
                },
            }
        )
    return levels


def smallest_kappa_at_zero_specificity(
    rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Smallest kappa at which every seed has pooled specificity zero.

    ``rows`` carry ``kappa``, ``seed``, and ``specificity``. A missing or
    non-finite specificity does not count as zero. The raw rows are returned
    with the threshold so a later table can show the five seeds.
    """
    by_kappa: Dict[float, List[Mapping[str, Any]]] = {}
    for row in rows:
        specificity = row.get("specificity")
        try:
            specificity_value = float(specificity)
        except (TypeError, ValueError):
            specificity_value = float("nan")
        key = float(row["kappa"])
        by_kappa.setdefault(key, []).append({**dict(row), "specificity": specificity_value})
    threshold = None
    for kappa in sorted(by_kappa):
        group = by_kappa[kappa]
        if group and all(
            value == 0.0
            for value in (float(item["specificity"]) for item in group)
            if value == value
        ) and all(float(item["specificity"]) == float(item["specificity"]) for item in group):
            threshold = kappa
            break
    return {
        "smallest_kappa_specificity_zero": threshold,
        "by_kappa": {str(key): by_kappa[key] for key in sorted(by_kappa)},
    }
