"""Approach #1 — Centralized Random Forest baseline.

Defense framing: a strong classical classifier with **no privacy preserved**
(every client's training data is pooled at a central server). Answers the
"how good can a normal classifier be if privacy is ignored?" row of the
baseline-table screenshot.

Pipeline
--------
1. ``partition_by_src_ip`` → ``select_useful_clients`` (same contract as
   :mod:`federated.orchestration.hfl_simulation`).
2. ``build_scaled_device_splits`` (same temporal 70/15/15 split, same scaler
   fit on pooled train, identical to the federated pipeline).
3. Pool every selected client's **train** rows into one matrix and fit a
   ``sklearn.ensemble.RandomForestClassifier`` once.
4. Evaluate per-client on the **test** split (matches the HFL final-test
   evaluation), then write per-client + macro / weighted / micro summary
   under ``reports/baselines/``.

Run from repo root:

    python federated/scripts/baselines/run_centralized_rf.py
    python federated/scripts/baselines/run_centralized_rf.py \
        --mode realistic_balanced --max-clients 8 --tag thesis
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd

from federated.scripts.baselines._common import (
    PROJECT_ROOT,
    REPORTS_DIR,  # noqa: F401 (re-exported for callers)
    add_cohort_args,
    aggregate_per_client_metrics,
    counts_from_y,
    resolve_cohort,
    stamped_summary_print,
    write_baseline_report,
)
from federated.drl_gateway.evaluate import per_client_metrics_from_counts
from federated.drl_gateway.prep import build_scaled_device_splits


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Centralized RandomForest baseline (no FL, no privacy).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_cohort_args(p)
    p.add_argument("--n-estimators", type=int, default=300)
    p.add_argument("--max-depth", type=int, default=0, help="0 means None (unbounded).")
    p.add_argument(
        "--class-weight",
        default="balanced_subsample",
        help="sklearn RF class_weight; `balanced_subsample` is the typical IDS choice.",
    )
    return p.parse_args()


def _per_client_test_eval(
    clf,
    feature_cols: List[str],
    device_test: Dict[str, pd.DataFrame],
    profiles: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for cid, frame in device_test.items():
        if frame is None or len(frame) == 0:
            continue
        X = frame[feature_cols].to_numpy(dtype=np.float32, copy=True)
        y = frame["label"].to_numpy(dtype=np.int32, copy=True)
        y_hat = clf.predict(X).astype(int)
        counts = counts_from_y(y, y_hat)
        extras: Dict[str, Any] = {
            "n_decisions": int(len(y)),
            "client_profile": str((profiles.get(cid) or {}).get("profile", "")),
        }
        # Random Forest exposes class probabilities, so we can also report
        # threshold-free metrics (ROC AUC / Average Precision). They live
        # next to the count-based ones in the per-client row; the macro /
        # weighted aggregator picks them up automatically as long as the
        # key starts with ``test_``.
        try:
            from sklearn.metrics import average_precision_score, roc_auc_score

            if hasattr(clf, "predict_proba") and np.unique(y).size > 1:
                proba = clf.predict_proba(X)
                if proba.shape[1] >= 2:
                    p1 = proba[:, 1]
                    extras["test_roc_auc"] = float(roc_auc_score(y, p1))
                    extras["test_average_precision"] = float(
                        average_precision_score(y, p1)
                    )
        except Exception:
            # Older sklearn / single-class y → silently skip; the count-
            # based metric set still carries the row.
            pass
        rows.append(
            per_client_metrics_from_counts(
                client_id=cid,
                counts=counts,
                n_test_samples=int(len(y)),
                extras=extras,
            )
        )
    return rows


def main() -> int:
    args = parse_args()
    started = time.time()

    cohort = resolve_cohort(args)
    print(
        f"[centralized_rf] cohort = {cohort.cohort_summary['profile_breakdown']} "
        f"({cohort.cohort_summary['n_selected_clients']} clients)",
        flush=True,
    )

    device_train, device_val, device_test, _device_meta, _scaler = build_scaled_device_splits(
        cohort.selected_clients,
        cohort.feature_cols,
    )

    pooled_train_frames = [device_train[cid] for cid in cohort.selected_client_ids]
    pooled_train = pd.concat(pooled_train_frames, ignore_index=True)
    X_train = pooled_train[cohort.feature_cols].to_numpy(dtype=np.float32, copy=True)
    y_train = pooled_train["label"].to_numpy(dtype=np.int32, copy=True)
    print(
        f"[centralized_rf] fitting RF on pooled train: n_rows={len(X_train)} "
        f"n_features={X_train.shape[1]} pos_frac={float(y_train.mean()):.4f}",
        flush=True,
    )

    from sklearn.ensemble import RandomForestClassifier

    max_depth = None if int(args.max_depth) <= 0 else int(args.max_depth)
    clf = RandomForestClassifier(
        n_estimators=int(args.n_estimators),
        max_depth=max_depth,
        random_state=int(args.seed),
        n_jobs=-1,
        class_weight=str(args.class_weight) if args.class_weight else None,
    )
    clf.fit(X_train, y_train)

    per_client = _per_client_test_eval(
        clf, cohort.feature_cols, device_test, cohort.profiles
    )
    summary = aggregate_per_client_metrics(per_client)
    elapsed = time.time() - started

    extra = {
        "rf_params": {
            "n_estimators": int(args.n_estimators),
            "max_depth": max_depth,
            "class_weight": str(args.class_weight) if args.class_weight else None,
            "seed": int(args.seed),
        },
        "n_features": int(X_train.shape[1]),
        "n_pooled_train_rows": int(len(X_train)),
        "split_train_frac": 0.7,
        "split_val_frac": 0.15,
    }
    json_path, md_path = write_baseline_report(
        approach="Centralized Random Forest",
        family="centralized_rf",
        args=args,
        cohort=cohort,
        summary=summary,
        per_client=per_client,
        extra=extra,
        elapsed_seconds=elapsed,
    )
    stamped_summary_print("centralized_rf", summary, elapsed)
    print(f"[centralized_rf] wrote {json_path.relative_to(PROJECT_ROOT)}", flush=True)
    print(f"[centralized_rf] wrote {md_path.relative_to(PROJECT_ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
