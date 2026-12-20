"""FedAvg: weighted average of vectors or dicts of numpy arrays."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np


def fedavg_vectors(
    vectors: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
) -> np.ndarray:
    """Weighted average of 1D arrays of the same shape.

    Use this for flattened model weights or any vector-valued updates.
    """
    if not vectors:
        raise ValueError("fedavg_vectors: empty list")
    w = np.asarray(weights if weights is not None else [1.0] * len(vectors), dtype=np.float64)
    if w.sum() <= 0:
        raise ValueError("fedavg_vectors: weights must sum to > 0")
    w = w / w.sum()
    acc = np.zeros_like(np.asarray(vectors[0], dtype=np.float64), dtype=np.float64)
    for v, wi in zip(vectors, w):
        acc += wi * np.asarray(v, dtype=np.float64)
    return acc.astype(vectors[0].dtype, copy=False)


def fedavg_nested_numpy_dicts(
    dicts: List[Dict[str, np.ndarray]],
    weights: Sequence[float] | None = None,
) -> Dict[str, np.ndarray]:
    """FedAvg for matching dicts of numpy arrays (e.g. exported weight tensors).

    Each dict must have the same keys; arrays per key must have identical shape.
    """
    if not dicts:
        raise ValueError("fedavg_nested_numpy_dicts: empty list")
    keys = set(dicts[0].keys())
    for d in dicts[1:]:
        if set(d.keys()) != keys:
            raise ValueError("fedavg_nested_numpy_dicts: mismatched keys across dicts")
    w = np.asarray(weights if weights is not None else [1.0] * len(dicts), dtype=np.float64)
    w = w / w.sum()
    out: Dict[str, np.ndarray] = {}
    for k in keys:
        stacked = [np.asarray(d[k], dtype=np.float64) for d in dicts]
        shapes = {a.shape for a in stacked}
        if len(shapes) != 1:
            raise ValueError(f"fedavg_nested_numpy_dicts: shape mismatch for key {k!r}")
        acc = np.zeros_like(stacked[0], dtype=np.float64)
        for a, wi in zip(stacked, w):
            acc += wi * a
        out[k] = acc.astype(dicts[0][k].dtype, copy=False)
    return out


def try_fedavg_torch_state_dicts(state_dicts, weights: Sequence[float] | None = None):
    """Optional: FedAvg for PyTorch state_dicts (requires torch).

    Returns a new state_dict (CPU tensors). Not used by smoke tests.
    """
    import torch

    if not state_dicts:
        raise ValueError("empty state_dicts")
    w = np.asarray(weights if weights is not None else [1.0] * len(state_dicts), dtype=np.float64)
    w = w / w.sum()
    keys = state_dicts[0].keys()
    out = {}
    for k in keys:
        acc = None
        for sd, wi in zip(state_dicts, w):
            t = sd[k].float().cpu()
            acc = wi * t if acc is None else acc + wi * t
        out[k] = acc
    return out
