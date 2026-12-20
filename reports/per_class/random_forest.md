# Per-attack-type breakdown — Random Forest

Test set: **19,173** flows (test_size=0.2, random_state=42, stratified by label).

Headline binary metrics on this split: accuracy=**0.9954**, precision=**0.9971**, recall=**0.9968**, F1=**0.9969**.

## Attack-type recall (detection rate)

| Attack type | # test flows | # detected (TP) | # missed (FN) | Recall |
|---|---:|---:|---:|---:|
| scanning | 982 | 982 | 0 | 1.0000 |
| password | 3,157 | 3,155 | 2 | 0.9994 |
| injection | 3,877 | 3,870 | 7 | 0.9982 |
| ddos | 2,546 | 2,541 | 5 | 0.9980 |
| xss | 1,724 | 1,718 | 6 | 0.9965 |
| dos | 1,326 | 1,320 | 6 | 0.9955 |
| backdoor | 365 | 362 | 3 | 0.9918 |
| mitm | 223 | 212 | 11 | 0.9507 |
| ransomware | 85 | 79 | 6 | 0.9294 |

## Benign class

| Type | # test flows | # correct | # false alarms (FP) | Specificity | FPR |
|---|---:|---:|---:|---:|---:|
| normal | 4,888 | 4,846 | 42 | 0.9914 | 0.0086 |

## Interpretation
- Hardest attack class: **ransomware** (recall = 0.9294, 6/85 missed).
- Easiest attack class: **scanning** (recall = 1.0000).
- The overall headline recall (0.9968) is dominated by the high-frequency classes (injection, password, ddos); rare classes such as mitm/ransomware/backdoor deserve dedicated reporting.
