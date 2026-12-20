"""Measure wall time, approximate communication cost, and optional RSS.

Use this in orchestration to compare bottlenecks (I/O vs aggregation vs future network).
`psutil` is optional: install for RSS deltas; otherwise only timings + pickle sizes run.
"""

from __future__ import annotations

import pickle
import sys
import time
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

try:
    import psutil

    _HAS_PSUTIL = True
except ImportError:
    psutil = None  # type: ignore
    _HAS_PSUTIL = False


class CostTracker:
    """Accumulates per-phase timings and payload-size proxies."""

    def __init__(self) -> None:
        self._phases: Dict[str, float] = {}
        self._bytes: Dict[str, int] = {}
        self._extras: Dict[str, Any] = {}
        self._proc = psutil.Process() if _HAS_PSUTIL else None

    def _rss_mb(self) -> Optional[float]:
        if self._proc is None:
            return None
        return self._proc.memory_info().rss / (1024 * 1024)

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        """Wall-clock time for a block (additive if the same name runs twice)."""
        t0 = time.perf_counter()
        mem0 = self._rss_mb()
        yield
        dt = time.perf_counter() - t0
        self._phases[name] = self._phases.get(name, 0.0) + dt
        mem1 = self._rss_mb()
        if mem0 is not None and mem1 is not None:
            key = f"{name}_rss_delta_mb"
            self._extras[key] = round(mem1 - mem0, 4)

    def pickle_payload_bytes(self, label: str, obj: Any) -> int:
        """Upper-bound proxy for serializing `obj` (e.g. model updates over the wire)."""
        try:
            raw = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as e:  # noqa: BLE001 — surface pickling limits in logs
            self._extras[f"{label}_pickle_error"] = str(e)
            return 0
        n = len(raw)
        self._bytes[label] = n
        return n

    def record_note(self, key: str, value: Any) -> None:
        self._extras[key] = value

    def snapshot(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "wall_time_seconds": dict(self._phases),
            "payload_bytes_pickle_estimate": dict(self._bytes),
        }
        rss = self._rss_mb()
        if rss is not None:
            out["process_rss_mb_end"] = round(rss, 2)
        if self._extras:
            out["extras"] = dict(self._extras)
        out["psutil_available"] = _HAS_PSUTIL
        return out


def total_wall_seconds(phases: Dict[str, float]) -> float:
    return float(sum(phases.values()))
