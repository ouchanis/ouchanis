# Operation costs & limitations

## What we log

| Signal | Meaning |
|--------|---------|
| `wall_time_seconds` | Per phase CPU time (I/O + compute); use to spot slow steps. |
| `payload_bytes_pickle_estimate` | `pickle` size of objects (proxy for **communication overhead** if you sent that blob). |
| `process_rss_mb_end` / `*_rss_delta_mb` | Resident set size if **`psutil`** is installed. |

## Install optional RSS tracking

```bash
pip install psutil
```

## Interpreting results

- **Large `load_csv`** → dataset I/O or RAM pressure on edge devices (document in thesis).
- **Large `partition` / groupby** → many devices or huge tables; consider indexing or fewer clients in the demo.
- **Large `fog_aggregation` vs `cloud_aggregation`** → with **one fog**, fog does almost all aggregation work; cloud is cheap (still logged for symmetry).
- **Payload bytes** → scales with model size; FL bottleneck is often **uplink** — compare bytes × rounds to a bandwidth budget in the report.

## Single fog (`n_fogs=1`)

Valid and common: one regional aggregator before the cloud. The code defaults to this for simplicity.
