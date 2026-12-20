"""
Centralized RandomForest baseline aligned with DRL device splits.

This reproduces the Phase-1 PDF recommendation: compare DRL against a strong
classical baseline using the same preprocessing and temporal device split.

Run from repository root:

    python federated/scripts/run_rf_baseline.py --mode realistic --max-clients 8 --min-flows 300
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

# Ensure repo root is importable even if executed from elsewhere.
# File: <repo>/federated/scripts/run_rf_baseline.py -> parents[2] == <repo>
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from federated.client.partition import load_clean_dataframe, partition_by_src_ip
from federated.drl_gateway.evaluate import classification_metrics_from_counts
from federated.drl_gateway.prep import build_scaled_device_splits, resolve_feature_columns
from federated.orchestration.hfl_simulation import select_useful_clients
from federated.paths import REPORTS_FL


def _counts_from_y(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return {"TP": tp, "TN": tn, "FP": fp, "FN": fn}


def _pool_xy(device_dict: Dict[str, Any], feature_cols: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    frames = [device_dict[cid] for cid in device_dict]
    if not frames:
        raise ValueError("No frames to pool.")
    import pandas as pd

    pooled = pd.concat(frames, ignore_index=True)
    X = pooled[feature_cols].to_numpy(dtype=np.float32, copy=True)
    y = pooled["label"].to_numpy(dtype=np.int32, copy=True)
    return X, y


def main() -> None:
    p = argparse.ArgumentParser(description="Centralized RF baseline (aligned device split)")
    p.add_argument("--mode", type=str, default="realistic")
    p.add_argument("--max-clients", type=int, default=8)
    p.add_argument("--min-flows", type=int, default=300)
    p.add_argument("--min-pos", type=int, default=50)
    p.add_argument("--min-neg", type=int, default=50)
    p.add_argument("--semi-min-pos", type=int, default=10)
    p.add_argument("--semi-min-neg", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-estimators", type=int, default=300)
    p.add_argument("--max-depth", type=int, default=0, help="0 means None (unbounded)")
    p.add_argument("--tag", type=str, default="")
    args = p.parse_args()

    df = load_clean_dataframe()
    all_clients = partition_by_src_ip(df, min_flows=int(args.min_flows))
    selected_client_ids = select_useful_clients(
        all_clients,
        max_clients=int(args.max_clients),
        mode=str(args.mode),
        min_pos=int(args.min_pos),
        min_neg=int(args.min_neg),
        semi_min_pos=int(args.semi_min_pos),
        semi_min_neg=int(args.semi_min_neg),
    )
    selected_clients = {cid: all_clients[cid] for cid in selected_client_ids if cid in all_clients}
    if not selected_clients:
        raise ValueError("No selected clients available for RF baseline.")

    feature_cols = resolve_feature_columns(selected_clients)
    device_train, device_val, _device_test, _device_meta, _scaler = build_scaled_device_splits(
        selected_clients,
        feature_cols,
    )

    X_train, y_train = _pool_xy(device_train, feature_cols)
    X_val, y_val = _pool_xy(device_val, feature_cols)

    from sklearn.ensemble import RandomForestClassifier

    max_depth = None if int(args.max_depth) <= 0 else int(args.max_depth)
    clf = RandomForestClassifier(
        n_estimators=int(args.n_estimators),
        max_depth=max_depth,
        random_state=int(args.seed),
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    clf.fit(X_train, y_train)

    y_hat = clf.predict(X_val).astype(int)
    counts = _counts_from_y(y_val, y_hat)
    metrics = classification_metrics_from_counts(counts)

    # Per-device metrics (helps thesis analysis for heterogeneity).
    per_device: Dict[str, Any] = {}
    for cid, frame in device_val.items():
        Xd = frame[feature_cols].to_numpy(dtype=np.float32, copy=True)
        yd = frame["label"].to_numpy(dtype=np.int32, copy=True)
        if len(yd) == 0:
            continue
        yh = clf.predict(Xd).astype(int)
        c = _counts_from_y(yd, yh)
        per_device[cid] = {"counts": c, **classification_metrics_from_counts(c)}

    run_id = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    tag = f"_{args.tag}" if args.tag else ""
    suffix = f"rf_baseline_{run_id}{tag}_{args.mode}_c{int(args.max_clients)}_mf{int(args.min_flows)}"

    report = {
        "kind": "centralized_rf_baseline",
        "report_suffix": suffix,
        "mode": str(args.mode),
        "selected_client_ids": list(selected_client_ids),
        "n_selected_clients": len(selected_client_ids),
        "n_feature_cols": len(feature_cols),
        "feature_cols": feature_cols,
        "rf_params": {
            "n_estimators": int(args.n_estimators),
            "max_depth": max_depth,
            "seed": int(args.seed),
            "class_weight": "balanced_subsample",
        },
        "val_counts": counts,
        "val_metrics": metrics,
        "val_per_device": per_device,
    }

    REPORTS_FL.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_FL / f"rf_baseline_{suffix}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()

