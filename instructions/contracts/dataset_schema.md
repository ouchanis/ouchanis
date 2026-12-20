# Dataset & message contracts (to enforce across baselines + FL + DRL)

## Tabular dataset (IoT flows)

**Planned mandatory columns after clean preprocess:**

- `label` — binary target (0 = benign, 1 = malicious); document encoding used in code.  
- `src_ip` — device identifier for partitioning (FL clients / device-based splits). May be dropped **only** when building feature matrix for tabular ML, not for FL partitioning.  
- Feature columns — must match a frozen list per experiment (version in `experiments/` config).

**Leakage policy:**

- Exclude identifiers that trivialize classification (exact IPs in feature vector vs use for grouping only).  
- `type` (attack family) — analysis only or drop for training; document choice.

## Federated rounds (planned)

- **Client → Fog:** local `state_dict` or weight vector + metadata (round id, client id); no raw CSV.  
- **Fog → Cloud:** averaged fog model + fog id.  
- **Optional:** sign or MAC on updates if `security/` implements it; otherwise document “honest-but-curious” server.

## DRL env (planned)

- Observation: windowed flow features (shape documented in `drl/env/iot_env.py`).  
- Actions: `{benign, malicious, continue}` or subset—must match `test_rl_env.ipynb` / thesis text.  
- Reward: document weights in one place (single source of truth).

## Validation on load

- Implement later: `assert` / pydantic / small validator that runs when loading CSV for each track.
