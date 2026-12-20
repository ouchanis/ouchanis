"""Fog-pooled control and the multi-fog comparison.

M3 copies another client's rows into the focal client's training buffer.
That copy stays inside one fog. It is pooling, not a claim that no data
moves. M1 only changes which clients are selected. M2 only changes which
parameter vectors are averaged.

The pooled control trains one detector on each fog's concatenated flows.
The hierarchical arm uses at least two fogs, disjoint clients, and no
copy. Only parameter vectors cross from fog to cloud. The hierarchical
claim is the gap between those per-fog detectors and the cloud aggregate.
A gap near zero is not a hierarchical gain.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Sequence

import pandas as pd

from federated.client.partition import assign_clients_to_fogs


def require_disjoint_fogs(client_ids: Sequence[str], n_fogs: int) -> Dict[int, List[str]]:
    """Partition ``client_ids`` across ``n_fogs``. Every client is in one fog.

    Two fogs are the minimum at which a cloud aggregate can differ from
    the node that already holds the rows.
    """
    if int(n_fogs) < 2:
        raise ValueError(
            "The fog-cloud comparison needs at least two fogs; "
            f"got n_fogs={n_fogs}."
        )
    fog_map = assign_clients_to_fogs(list(client_ids), n_fogs=int(n_fogs))
    seen: List[str] = []
    for members in fog_map.values():
        for client_id in members:
            if client_id in seen:
                raise ValueError(f"Client {client_id} is assigned to more than one fog.")
            seen.append(client_id)
    missing = sorted(set(client_ids) - set(seen))
    if missing:
        raise ValueError("Fog assignment dropped clients: " + ", ".join(missing))
    empty = [fog_id for fog_id, members in fog_map.items() if not members]
    if empty:
        raise ValueError(
            "Not enough clients for the requested fogs; empty fog ids: "
            + ", ".join(str(fog_id) for fog_id in empty)
        )
    return fog_map


def pooled_frame(frames: Mapping[str, pd.DataFrame], client_ids: Sequence[str]) -> pd.DataFrame:
    """Concatenate the named clients' rows. This is the fog-pooled training set."""
    parts = []
    for client_id in client_ids:
        if client_id not in frames:
            raise KeyError(f"No frame for client {client_id}")
        parts.append(frames[client_id])
    if not parts:
        raise ValueError("A fog pool needs at least one client.")
    return pd.concat(parts, ignore_index=True)


def specificity_gap(cloud: float | None, per_fog: Sequence[float]) -> Dict[str, float] | None:
    """Cloud specificity minus the mean of the per-fog pooled detectors."""
    if cloud is None or not per_fog:
        return None
    fog_values = [float(value) for value in per_fog]
    mean_fog = sum(fog_values) / len(fog_values)
    return {
        "cloud_specificity": float(cloud),
        "mean_fog_specificity": mean_fog,
        "gap": float(cloud) - mean_fog,
    }


def hierarchical_claim(gap: float | None, *, epsilon: float = 0.01) -> str:
    """Name the comparison. A small gap is not a hierarchical gain."""
    if gap is None:
        return "unmeasured"
    if gap > float(epsilon):
        return "cloud_beats_fog_pool"
    if gap < -float(epsilon):
        return "fog_pool_beats_cloud"
    return "no_hierarchical_gain"


def aggregate_claims(claims: Sequence[str]) -> str:
    """One label when every seed agrees. Disagreement is not a gain."""
    labels = [str(claim) for claim in claims]
    if not labels or any(label == "unmeasured" for label in labels):
        return "unmeasured"
    if len(set(labels)) == 1:
        return labels[0]
    return "seeds_disagree"
