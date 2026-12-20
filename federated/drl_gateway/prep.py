"""Build per-device train/val/test tables + scaler (aligned with HFL client IDs and temporal split)."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from federated.client.local_trainer import select_numeric_feature_columns
from federated.client.partition import temporal_slice_per_device


def _nonconstant_columns(df: pd.DataFrame, cols: List[str]) -> List[str]:
    out: List[str] = []
    for c in cols:
        if c not in df.columns:
            continue
        if df[c].nunique(dropna=True) > 1:
            out.append(c)
    return out


def resolve_feature_columns(selected_clients: Dict[str, pd.DataFrame]) -> List[str]:
    """Numeric feature columns shared by HFL-style tabular data; drop zero-variance on pooled train."""
    if not selected_clients:
        raise ValueError("selected_clients is empty.")
    pooled = pd.concat(selected_clients.values(), ignore_index=True)
    base = select_numeric_feature_columns(pooled)
    return _nonconstant_columns(pooled, base)


def build_scaled_device_splits(
    selected_clients: Dict[str, pd.DataFrame],
    feature_cols: List[str],
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> Tuple[
    Dict[str, pd.DataFrame],
    Dict[str, pd.DataFrame],
    Dict[str, pd.DataFrame],
    Dict[str, Dict[str, Any]],
    StandardScaler,
]:
    """Per-device temporal slices, scaler fit on concatenated train only."""
    device_data_train: Dict[str, pd.DataFrame] = {}
    device_data_val: Dict[str, pd.DataFrame] = {}
    device_data_test: Dict[str, pd.DataFrame] = {}
    device_meta: Dict[str, Dict[str, Any]] = {}

    for cid, raw in selected_clients.items():
        drop_ip = raw.drop(columns=["src_ip"], errors="ignore")
        tr, va, te = temporal_slice_per_device(drop_ip, train_frac=train_frac, val_frac=val_frac)
        device_data_train[cid] = tr.reset_index(drop=True)
        device_data_val[cid] = va.reset_index(drop=True)
        device_data_test[cid] = te.reset_index(drop=True)
        mal_ratio = float(drop_ip["label"].mean())
        device_meta[cid] = {
            "name": f"Device_{str(cid).replace('.', '_').replace(':', '_')}",
            "attack_prob": round(max(mal_ratio, 0.05), 3),
        }

    train_frames = [device_data_train[cid] for cid in device_data_train]
    train_all = pd.concat(train_frames, ignore_index=True)
    scaler = StandardScaler()
    scaler.fit(train_all[feature_cols])

    def _scale(data_dict: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
        out: Dict[str, pd.DataFrame] = {}
        for ip, frame in data_dict.items():
            scaled = frame.copy()
            scaled[feature_cols] = scaler.transform(frame[feature_cols]).astype(np.float32)
            out[ip] = scaled
        return out

    return (
        _scale(device_data_train),
        _scale(device_data_val),
        _scale(device_data_test),
        device_meta,
        scaler,
    )
