# IoT availability study — HFL FedAvg (realistic non-IID)

- Device: `cpu`  
- Aggregator: `fedavg` (mu=0.0)  
- Learning rate: 0.0001  
- Local epochs: 2  
- Seeds: [42]  
- Rounds: 1  
- IoT floor K: 1  
- Pure-Bernoulli condition: skipped  
- Total runs: 2 (ok=2, failed=0)

## Aggregated (mean ± pstdev across seeds)

| Condition | Availability | K | n_seeds | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|
| full_participation | none | 1 | 1 | 0.8102 ± 0.0000 | 0.9404 ± 0.0000 |
| iot_floor_k1 | iot_realistic | 1 | 1 | 0.0225 ± 0.0000 | 0.0123 ± 0.0000 |

## All runs

| Condition | Seed | Rounds | K | Macro F1 | Weighted F1 | Elapsed (s) | OK |
|---|---:|---:|---:|---:|---:|---:|---|
| full_participation | 42 | 1 | 1 | 0.8102 | 0.9404 | 2.7 | yes |
| iot_floor_k1 | 42 | 1 | 1 | 0.0225 | 0.0123 | 0.6 | yes |
