"""Partition the clean dataset into clients (by device) and assign clients to fog nodes."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from federated.paths import CLEAN_CSV


def load_clean_dataframe(csv_path: Path | None = None) -> pd.DataFrame:
    """Load `iot_dataset_clean.csv` (same file as tabular + LSTM baselines)."""
    path = csv_path or CLEAN_CSV
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Expected pfe-dataset-main/iot_dataset_clean.csv at repo root."
        )
    return pd.read_csv(path, low_memory=False)


def partition_by_src_ip(
    df: pd.DataFrame,
    device_col: str = "src_ip",
    min_flows: int = 1,
) -> Dict[str, pd.DataFrame]:
    """One client = one `src_ip`; drop devices with fewer than `min_flows` rows."""
    if device_col not in df.columns:
        raise KeyError(f"Missing column {device_col!r}; cannot build device clients.")
    parts: Dict[str, pd.DataFrame] = {}
    for ip, g in df.groupby(device_col, sort=False):
        if len(g) < min_flows:
            continue
        parts[str(ip)] = g.reset_index(drop=True)
    return parts


def assign_clients_to_fogs(
    client_ids: List[str],
    n_fogs: int,
) -> Dict[int, List[str]]:
    """Round-robin assignment: fog j gets clients j, j+n_fogs, j+2n_fogs, ..."""
    if n_fogs < 1:
        raise ValueError("n_fogs must be >= 1")
    fogs: Dict[int, List[str]] = {i: [] for i in range(n_fogs)}
    for idx, cid in enumerate(sorted(client_ids)):
        fogs[idx % n_fogs].append(cid)
    return fogs


def temporal_slice_per_device(
    df_device: pd.DataFrame,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """First train_frac train, next val_frac val, remainder test (time order preserved)."""
    n = len(df_device)
    i1 = int(n * train_frac)
    i2 = int(n * (train_frac + val_frac))
    train = df_device.iloc[:i1]
    val = df_device.iloc[i1:i2]
    test = df_device.iloc[i2:]
    return train, val, test
