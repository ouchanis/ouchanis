# Baseline scripts

One script per comparison. Each script uses the same client contract as the trainer: partition by `src_ip`, select the cohort, then a temporal 70/15/15 split with the scaler fit on the pooled training rows.

A report under `reports/baselines/` contains the args, the cohort, macro / weighted / micro metrics, and the per-client counts. The opening section is the safety headline: pooled specificity, recall, balanced accuracy, micro-F1, and Matthews correlation. Macro F1 follows that section and is not the safety headline. An undefined per-class score on a single-class client is coerced to zero, so the unweighted mean can hide a collapse that the pooled counts show.

## Full schedule

Pass `--revision-protocol` to use seeds `0, 1, 2, 3, 42`, 30 federated rounds, 50,000 DRL environment steps per client per round, and 1,000,000 centralized environment steps for DQN, A2C, and PPO. Supervised local training stays in epochs. `--rounds`, `--seeds`, and `--drl-local-timesteps` still override those defaults.

`run_all.py --revision-protocol` writes `revision_run_all_<tag>_multiseed.json` and `revision_run_all_<tag>_intervals.json`. A run without that flag writes `all_approaches_summary.json`. New runs write new files. The centralized notebook runner writes a new metrics file and leaves an existing `drl_test_metrics.json` in place.

## Mechanisms

The realistic per-IP cohort is mostly single-class. Averaging those policies with the mixed clients is the collapse this comparison measures.

1. **M1, balanced selection.** `--mode realistic_balanced` caps single-class clients at `one_class_to_mixed_ratio` times the number of mixed clients kept. The default ratio is `1.5`. `--mode realistic` keeps the unbalanced top clients. The kappa sweep does not use this cap as its axis. It freezes the selected identities and collapses mixed clients to their majority label.
2. **M2, profile clustering.** Clients with the same traffic profile average together. `--no-cluster` turns it off.
3. **M3, within-fog copy.** `--drl-augment-target-minority-frac` above zero copies other clients' rows into the focal training buffer. The copy stays inside that fog. This is pooling. `--no-augment` leaves it off. Device-level locality is not a goal of M3, because the fog gateway already sees those flows.

`run_hfl_drl.py` defaults to `--n-fogs 1`. One fog makes the cloud average a single fog update. The two-fog, no-copy comparison is `run_fog_controls.py`.

FedProx does not change the cloud average. `--prox-mu` adds the client-side penalty toward the broadcast policy. `aggregator=fedavg` forces that penalty to zero. The DRL sweep is `run_fedprox_drl_sweep.py`.

A client that misses a round is skipped. It is not retried.

## Scripts

| Approach | Script | What it trains |
|----------|--------|----------------|
| Centralized RF | `run_centralized_rf.py` | One random forest on the pooled rows. |
| Centralized DRL | `run_centralized_drl.py` | One SB3 agent on the pooled gateway. |
| Local-only DRL | `run_local_only_drl.py` | One SB3 agent per client, no average. |
| FedAvg + DRL | `run_fedavg_drl.py` | FedAvg on policy weights. No clustering, no augmentation. |
| Standard HFL | `run_standard_hfl.py` | Supervised MLP, LSTM, or GRU, fog then cloud. |
| HFL + DRL | `run_hfl_drl.py` | Profile clustering and optional within-fog augmentation. |
| Kappa schedule | `run_kappa_sweep.py` | Fixed client ids. Collapse mixed clients. Plan only until `--execute`. |
| FedProx schedule | `run_fedprox_drl_sweep.py` | DRL proximal penalty on the plain FedAvg cohort. Plan only until `--execute`. |
| Fog control | `run_fog_controls.py` | One pooled detector per fog, and a two-fog hierarchical arm with augmentation off. Plan only until `--execute`. |

## Commands

From the repository root. These short settings are a check before the full schedule.

```bash
python federated/scripts/baselines/run_centralized_rf.py --tag check
python federated/scripts/baselines/run_centralized_drl.py --algos DQN --timesteps 256 --tag check
python federated/scripts/baselines/run_local_only_drl.py --algo DQN --timesteps 256 --tag check
python federated/scripts/baselines/run_fedavg_drl.py --algo dqn --rounds 1 --drl-local-timesteps 256 --seeds 0 --tag check
python federated/scripts/baselines/run_standard_hfl.py --local-model mlp --rounds 1 --tag check
python federated/scripts/baselines/run_hfl_drl.py --algo dqn --rounds 1 --drl-local-timesteps 256 --seeds 0 --no-augment --tag check
```

The full schedule:

```bash
python federated/scripts/baselines/run_fedavg_drl.py --revision-protocol
python federated/scripts/baselines/run_hfl_drl.py --revision-protocol
python federated/scripts/baselines/run_all.py --revision-protocol
python federated/scripts/baselines/run_kappa_sweep.py --execute --revision-protocol
python federated/scripts/baselines/run_fedprox_drl_sweep.py --execute --revision-protocol
python federated/scripts/baselines/run_fog_controls.py --execute --revision-protocol
```

The notebook centralized entry point is `federated/scripts/run_centralized_drl_notebook.py --revision-protocol`. It refuses to write a file named `drl_test_metrics.json`.

## Ablations

```bash
python federated/scripts/baselines/run_hfl_drl.py --mode realistic --tag ablate_realistic
python federated/scripts/baselines/run_hfl_drl.py --no-augment --tag ablate_no_augment
python federated/scripts/baselines/run_hfl_drl.py --no-cluster --tag ablate_no_cluster
python federated/scripts/baselines/run_hfl_drl.py --n-fogs 2 --no-augment --tag ablate_two_fog
python federated/scripts/baselines/run_hfl_drl.py --drl-personalize-finetune-timesteps 0 --tag ablate_no_finetune
```

## Outputs

- `reports/baselines/<family>_<run_id>_<tag>_<mode>_c<n>_mf<n>_seed<n>.json` and the matching `.md`.
- `reports/baselines/all_approaches_summary.json` only when `run_all.py` is run without `--revision-protocol`.
- `reports/baselines/revision_run_all_<tag>_multiseed.json` and `revision_run_all_<tag>_intervals.json` when `run_all.py` is run with `--revision-protocol`.
- `reports/baselines/revision_kappa_schedule.json`, `revision_fedprox_drl_schedule.json`, and `revision_fog_controls.json` from the three plan scripts. `--tag smoke` writes a separate file. `--execute` records the trained rows in the file for that tag.
