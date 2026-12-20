# Target architecture (supervisor vision)

This document describes where the project is headed. **Implementation will land in the packages below** (`federated/`, `security/`, `drl/`). Legacy code under `src/`, `pfe-baseline-2-main/`, and `pfe-dataset-main/` stays until migrated.

## Layers

1. **Clients (IoT / edge)**  
   Hold local flow-level data (partitioned by device / subnet). Run local training for federated rounds. **Do not** ship raw traces upward—only model updates (or encrypted payloads if `security/` is used).

2. **Fog**  
   Aggregates updates from a subset of clients (e.g. FedAvg). Sends fog-level model to cloud. Optional: local inference cache, reputation scratchpad.

3. **Cloud**  
   Aggregates fog models into a global model. Holds or coordinates **global test** protocol (document who owns test devices).

## Tracks (split on purpose)

| Track | Role |
|-------|------|
| **Federated supervised** | Scalable alignment with HFL thesis story; comparisons: hierarchical FL vs centralized training. |
| **DRL** | Centralized or edge policy (Gymnasium env); compare to RF/LSTM; **FedRL** = future work unless scope explodes. |

## Security (incremental)

- **Minimum:** document threat model; assume TLS on client→fog and fog→cloud in deployment story.  
- **Stretch:** secure aggregation, homomorphic encryption—only if made an explicit research objective (high cost).

## Diagram (conceptual)

```text
[ IoT client_1 ] ──┐
[ IoT client_2 ] ──┼──► [ Fog A ] ──┐
[ ...         ] ──┘                  ├──► [ Cloud ] ──► global model + eval
[ IoT client_k ] ──┐                  │
[ ...         ] ──┼──► [ Fog B ] ──┘
```

**Single fog:** use only **Fog A** (all clients → one fog → cloud). This is a valid, simpler hierarchical design and is the **default** in the smoke test (`n_fogs=1`).

See also `contracts/dataset_schema.md` and `docs/PROJECT_LAYOUT.md`.
