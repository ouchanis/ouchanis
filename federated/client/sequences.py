"""Sliding-window sequences for federated LSTM (same row order as temporal splits)."""

from __future__ import annotations

import numpy as np


def rows_to_supervised_sequences(
    X: np.ndarray,
    y: np.ndarray,
    seq_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Stack overlapping windows; label = target at **last** timestep (TON-IoT LSTM convention).

    Parameters
    ----------
    X
        ``(N, F)`` float32 feature rows (time-ordered within the client).
    y
        ``(N,)`` binary labels aligned with ``X``.
    seq_len
        Window length (must be ``>= 2`` and ``<= N``).

    Returns
    -------
    X_seq
        ``(N - seq_len + 1, seq_len, F)``.
    y_seq
        ``(N - seq_len + 1,)`` with ``y_seq[i] == y[i + seq_len - 1]``.
    """
    if seq_len < 2:
        raise ValueError("seq_len must be >= 2 for sequence models.")
    n = int(X.shape[0])
    if n < seq_len:
        raise ValueError(
            f"Need at least seq_len={seq_len} rows for sequences; got n={n}."
        )
    f = int(X.shape[1])
    out_n = n - seq_len + 1
    out = np.zeros((out_n, seq_len, f), dtype=np.float32)
    y_out = np.zeros(out_n, dtype=np.float32)
    for i in range(out_n):
        out[i] = X[i : i + seq_len].astype(np.float32, copy=False)
        y_out[i] = float(y[i + seq_len - 1])
    return out, y_out
