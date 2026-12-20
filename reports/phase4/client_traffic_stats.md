# Per-client traffic distribution stats

Same partition / selection contract as the HFL trainer (`federated/scripts/run_hfl_training.py`), so rows below map row-for-row onto the clients that produced the `training_loop_*.json` reports under `federated/reports/`.

- Mode: `realistic`  · Max clients: `8`  · Min flows: `300`
- Selection thresholds (controlled): min_pos=`50`, min_neg=`50`  · semi: pos=`10`, neg=`10`
- Temporal split: train=`0.7` · val=`0.15` · test=`0.15`

## Cohort summary

- Clients: **8**
- Profile breakdown: `mixed`=2, `malicious_only`=5, `benign_only`=1
- Total flows: **75419** (benign=`4420`, malicious=`70999`, cohort malicious rate=`0.9414`)
- Per-client flows: min=`524`, median=`3193`, max=`32931`
- Per-client malicious rate (mean / median across clients): `0.8139` / `1.0000`
- Top attack types in cohort: `injection`=19879, `password`=16008, `ddos`=12277, `xss`=8744, `dos`=6502, `scanning`=4556

## Per-client table

| client_id | profile | n_flows | n_benign | n_malicious | malicious_rate | pos_weight_neg_over_pos | dominant_attack_type | n_distinct_attack_types | proto_dominant | n_train_flows | n_val_flows | n_test_flows |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 192.168.1.180 | benign_only | 2460 | 2460 | 0 | 0.0000 | — |  | 0 | udp | 1722 | 369 | 369 |
| 192.168.1.31 | malicious_only | 24363 | 0 | 24363 | 1.0000 | 0.0000 | injection | 6 | tcp | 17054 | 3654 | 3655 |
| 192.168.1.32 | malicious_only | 9986 | 0 | 9986 | 1.0000 | 0.0000 | xss | 2 | tcp | 6990 | 1498 | 1498 |
| 192.168.1.39 | malicious_only | 692 | 0 | 692 | 1.0000 | 0.0000 | dos | 1 | tcp | 484 | 104 | 104 |
| 192.168.1.36 | malicious_only | 537 | 0 | 537 | 1.0000 | 0.0000 | xss | 1 | tcp | 375 | 81 | 81 |
| 192.168.1.34 | malicious_only | 524 | 0 | 524 | 1.0000 | 0.0000 | mitm | 2 | tcp | 366 | 79 | 79 |
| 192.168.1.30 | mixed | 32931 | 45 | 32886 | 0.9986 | 0.0014 | ddos | 5 | tcp | 23051 | 4940 | 4940 |
| 192.168.1.193 | mixed | 3926 | 1915 | 2011 | 0.5122 | 0.9523 | backdoor | 2 | tcp | 2748 | 589 | 589 |

_Full per-client columns (top-K attack fractions, traffic-volume mean/median per flow, per-split positive/negative counts) live in `client_traffic_stats.csv` and `client_traffic_stats.json`._
