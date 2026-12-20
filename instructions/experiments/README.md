# Experiment configurations

## Template

Copy **`template.yaml`** to a new name (e.g. `hfl_baseline.yaml`) and adjust.  
YAML loading in `hfl_simulation.run_training_loop` is not wired yet — use this file as a checklist.

## Planned contents

- Fields: `seed`, `data`, `hierarchy`, `training`, `model`, `aggregation`, `evaluation`.

## Smoke test (no YAML required)

From repo root: `python -m federated` — see `reports/federated/smoke_test.json`.
