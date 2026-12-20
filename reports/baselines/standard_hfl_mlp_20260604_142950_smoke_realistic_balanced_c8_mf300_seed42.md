# Standard HFL (MLP)

- Family: `standard_hfl_mlp`
- Mode: `realistic_balanced`
- one_class_to_mixed_ratio: `1.5`
- max_clients: `8` · min_flows: `300` · seed: `42`
- n_selected_clients: `5` · profile: `{'mixed': 2, 'malicious_only': 2, 'benign_only': 1}`
- cohort_malicious_rate: `0.9400`
- elapsed_seconds: `3.6`

## Final summary

| Metric | Macro | Weighted | Micro |
|---|---:|---:|---:|
| Accuracy | 0.6623 | 0.9282 | 0.9282 |
| Precision | 0.6635 | 0.9302 | 0.9301 |
| Recall | 0.7988 | 0.9646 | 0.9979 |
| F1 | 0.6958 | 0.9380 | 0.9628 |
| Specificity | 0.0000 | 0.0000 | 0.0000 |
| FPR | 0.4000 | 0.0867 | 1.0000 |
| FNR | 0.0012 | 0.0020 | 0.0021 |
| Balanced Acc. | 0.3994 | 0.4823 | 0.4989 |
| MCC | 0.0000 | 0.0000 | -0.0122 |

Confusion totals: TP=`10258` TN=`0` FP=`771` FN=`22`

## Per-client breakdown

| client_id | profile | n_test | accuracy | precision | recall | f1 | fpr | fnr | TP | TN | FP | FN |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 192.168.1.193 | mixed | 589 | 0.3175 | 0.3175 | 1.0000 | 0.4820 | 1.0000 | 0.0000 | 187 | 0 | 402 | 0 |
| 192.168.1.30 | mixed | 4940 | 0.9980 | 1.0000 | 0.9980 | 0.9990 | 0.0000 | 0.0020 | 4930 | 0 | 0 | 10 |
| 192.168.1.31 | malicious_only | 3655 | 0.9973 | 1.0000 | 0.9973 | 0.9986 | 0.0000 | 0.0027 | 3645 | 0 | 0 | 10 |
| 192.168.1.32 | malicious_only | 1498 | 0.9987 | 1.0000 | 0.9987 | 0.9993 | 0.0000 | 0.0013 | 1496 | 0 | 0 | 2 |
| 192.168.1.180 | benign_only | 369 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0 | 0 | 369 | 0 |
