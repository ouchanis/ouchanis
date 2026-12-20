"""IoT-style client availability for cross-device FL (partial participation).

Each selected client (``src_ip``) is assigned a *device profile* deterministically
from its id. Each training round, clients participate independently with a
Bernoulli draw at their profile's participation probability (FedAvg with
partial participation; McMahan et al., 2017).

Profiles model wall-powered vs battery vs LPWAN sleep vs mobile intermittency.
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Sequence

import numpy as np

# Canonical profile names (stable for reports).
PROFILE_ALWAYS_ON = "always_on"
PROFILE_BATTERY = "battery_periodic"
PROFILE_SLEEP = "sleep_cycled_lpwan"
PROFILE_MOBILE = "mobile_intermittent"

_PROFILE_ORDER = (
    PROFILE_ALWAYS_ON,
    PROFILE_BATTERY,
    PROFILE_SLEEP,
    PROFILE_MOBILE,
)

# Default federated rounds when ``--availability-profile=iot_realistic`` and the
# user omits ``--rounds`` (see ``run_hfl_training``). Shared with figure discovery.
IOT_REALISTIC_DEFAULT_ROUNDS = 20

# If a Bernoulli round draws too few devices, top up to this many participants
# (deterministic tie-break). Models “server waits for K responders” / straggler
# mitigation; only applied when ``availability_profile == "iot_realistic"``.
IOT_DEFAULT_MIN_ACTIVE_CLIENTS = 3


def _digest_int(client_id: str) -> int:
    """Stable 256-bit integer from client id (do not use built-in ``hash`` — salted per process)."""
    return int(hashlib.sha256(client_id.encode("utf-8")).hexdigest(), 16)


def _profile_and_p_for_index(client_id: str, profile_index: int) -> tuple[str, float]:
    """Pick profile by ``profile_index`` (round-robin slot); ``p`` jitter from stable hash of id."""
    name = _PROFILE_ORDER[profile_index % len(_PROFILE_ORDER)]
    frac = (_digest_int(client_id) % 10_000) / 10_000.0
    if name == PROFILE_ALWAYS_ON:
        return name, 0.95
    if name == PROFILE_BATTERY:
        return name, 0.50 + frac * 0.20
    if name == PROFILE_SLEEP:
        return name, 0.20 + frac * 0.10
    return name, 0.10 + frac * 0.10


def build_iot_client_metadata(client_ids: Sequence[str]) -> Dict[str, dict[str, float | str]]:
    """Per-client IoT profile and Bernoulli parameter ``p_participate``.

    Profiles are assigned in round-robin order over ``sorted(client_ids)`` so a
    fixed cohort of eight clients maps to two devices per profile class (hash
    alone can skew heavily for a small set of IP strings).
    """
    out: Dict[str, dict[str, float | str]] = {}
    for i, cid in enumerate(sorted(client_ids)):
        name, p = _profile_and_p_for_index(cid, i)
        out[cid] = {"profile": name, "p_participate": float(p)}
    return out


def ensure_min_active_clients(
    bernoulli_active: Sequence[str],
    all_client_ids: Sequence[str],
    min_k: int,
    round_idx: int,
    base_seed: int,
) -> List[str]:
    """Return at least ``min_k`` clients when possible, preserving Bernoulli order first.

    Extra clients (if any) are chosen uniformly at random without replacement
    from those inactive after the Bernoulli step, using a round-local RNG keyed
    by ``(base_seed, round_idx)``.
    """
    active = list(dict.fromkeys(bernoulli_active))
    cap = min(max(1, int(min_k)), len(all_client_ids))
    if len(active) >= cap:
        return active
    act_set = set(active)
    inactive = sorted(c for c in all_client_ids if c not in act_set)
    need = cap - len(active)
    if need <= 0 or not inactive:
        return active
    rng = np.random.default_rng(
        (int(base_seed) * 50_000_011 + int(round_idx) * 101_111 + cap * 17) & (2**64 - 1)
    )
    perm = rng.permutation(len(inactive))
    extras = [inactive[i] for i in perm[:need]]
    return active + extras


def sample_active_clients(
    round_idx: int,
    client_ids: Sequence[str],
    client_iot_metadata: Dict[str, dict[str, float | str]],
    base_seed: int,
) -> List[str]:
    """Return client ids that participate this round (Bernoulli per client).

    ``client_iot_metadata`` maps each id to ``{"profile", "p_participate"}``.
    If every draw fails (unlikely), all clients participate that round so the
    global model always receives at least one update.
    """
    rng = np.random.default_rng((int(base_seed) * 1_000_003 + int(round_idx) * 97_981) & (2**64 - 1))
    active: List[str] = []
    for cid in client_ids:
        p = float(client_iot_metadata[cid]["p_participate"])
        if rng.random() < p:
            active.append(cid)
    if not active:
        return list(client_ids)
    return active
