"""Serializable payloads between clients, fog, and cloud.

Wire transport (MQTT/TLS, HTTP, or in-process) can wrap the same logical payloads.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class ClientUpdate:
    """Client → fog (or cloud in flat FL)."""

    round_idx: int
    client_id: str
    fog_id: int
    n_samples: int
    # Serialized weights: numpy dict pickle, torch state_dict bytes, or path to blob
    payload: bytes
    meta: Optional[Dict[str, Any]] = None


@dataclass
class FogUpdate:
    """Fog → cloud."""

    round_idx: int
    fog_id: int
    n_samples: int  # sum of client n_samples under this fog
    payload: bytes


@dataclass
class GlobalBroadcast:
    """Cloud → fog → clients."""

    round_idx: int
    payload: bytes
