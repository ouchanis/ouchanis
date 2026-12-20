# Phase 4 - Federated DRL improvements (DQN / PPO / A2C)

This pass targets the flat federated-DRL macro F1 reported in
`reports/phase4/final_improvement_results.md` (DQN held at ~0.75 across
budgets, A2C ~0.74, PPO ~0.62) and the open gap called out in
`reports/phase4/federated_lstm_drl_kaggle.md` ("A2C and PPO federated runs
were not re-executed").

## The 0.75 ceiling is mostly a metric artifact

Before tuning anything, look at the realistic per-IP client mix the
selection logic actually produces (8 clients):

- **1 benign_only** (`192.168.1.180`, 0 pos / 2460 neg)
- **5 malicious_only** (`.31, .32, .34, .36, .39`)
- **2 mixed** (`.193` balanced, `.30` is 32886 / 45 — practically
  malicious-only)

Both the supervised and DRL paths report
`macro_test_f1 = mean across clients of binary F1 for the malicious
class`. For a benign-only client there are *no positives*, so the binary
malicious-class F1 is mathematically locked to 0 (TP = FN = 0 → both
precision and recall undefined → forced to 0 with `zero_division=0`).
That single client subtracts ~0.125 from the macro average no matter how
good the policy is.

With one shared global policy across 8 such clients, the **best
attainable** macro F1 with a "predict malicious when in doubt" policy is
roughly `(5*1.0 + 2*0.85 + 0) / 8 ≈ 0.84`; anything below that is
training quality, anything above requires either profile-specific
policies or per-client personalization. The first sweep landed at 0.75,
which is what you'd expect when the averaged policy starts collapsing
mixed-client F1 toward 0 as well.

This is *exactly* why the supervised GRU jumped from 0.6046 to 0.8689 in
`final_improvement_results.md` once profile clustering was turned on —
the recurrent encoder was already strong, the cluster split just stopped
benign-only and malicious-only clients from cancelling each other in the
FedAvg average. The DRL path used to be guarded *against* doing the same
thing.

## The three independent fixes

1. **Profile-cluster FedAvg for DRL (new — the headline lever)**: removes
   the historical "supervised only" guard and runs one averaged policy
   per `{benign_only, malicious_only, mixed}` cluster. Each client
   trains, contributes to, and is evaluated with *only* its cluster's
   policy. This is the direct FL+RL analogue of the supervised cluster
   pass that delivered the +0.26 macro F1 on GRU.
2. **Round-aware per-algorithm SB3 presets**: better local convergence
   per FL round (soft target updates for DQN, entropy + `target_kl` for
   PPO, conservative A2C). See section 4.
3. **Personalized FL+RL evaluation**: each client briefly fine-tunes the
   FedAvg policy on its own train split before metrics — the FedAvg
   contract upstream is unchanged. See section 5.

## 3. Profile-cluster FedAvg for DRL (new — headline lever)

`federated/orchestration/hfl_simulation.py` previously hard-rejected
`cluster_strategy='profile'` for any `drl_*` local model. That guard is
gone. The DRL training, fog/cloud aggregation and final evaluation now
mirror the supervised cluster path one-for-one:

- Per round, each client starts from `cluster_state_dicts[client_cluster]`
  (or the seed global on round 1) instead of the single global policy.
- Per cluster, the fog aggregates only its own clients and the cloud step
  averages those fog updates back into the cluster's policy.
- At eval time the SB3 evaluator is called once per cluster, with the
  cluster's policy, on the cluster's clients only — that is what each
  client would *actually* receive in a clustered deployment.
- The best-local baseline is restricted per cluster too, so the FedAvg vs
  best-last-local comparison stays apples-to-apples.

Wire it through the existing CLI:

```bash
python federated/scripts/run_hfl_training.py --local-model drl_dqn \
    --aggregator fedavg --modes realistic --rounds 3 \
    --drl-local-timesteps 30000 \
    --cluster-strategy profile
```

The new sweep script (section 6) defaults to `--cluster-strategies profile`
since that is the headline win.

## 4. Per-algorithm hyperparameter tuning

`federated/client/local_drl_fedavg.py` uses **round-aware** schedules:
when a global FedAvg (or cluster) init is provided (round > 1), learning
rate and exploration shrink so the averaged policy is gently refined
rather than overwritten.

| Algo | Knob | Before | After (fresh / continuing) | Why |
|---|---|---|---|---|
| DQN | learning_rate | 3e-4 (both) | 5e-4 / 2e-4 | warmer first round, gentler refinement |
| DQN | target updates | hard every 1000 | **soft `tau=0.005`, `target_update_interval=1`** | Polyak averaging is much smoother under non-IID drift |
| DQN | batch_size | 128 | 256 | lower-variance Q updates |
| DQN | train_freq / gradient_steps | 4 / 1 | 4 / 2 | more sample reuse per env step |
| DQN | exploration_fraction | 0.42 / 0.22 | 0.55 / 0.18 | broader initial coverage, tighter exploit later |
| DQN | max_grad_norm | 5.0 | 10.0 | loosen during averaging shocks |
| PPO | learning_rate | 3e-4 (both) | 3e-4 / 1e-4 | shrink LR when continuing |
| PPO | n_epochs | 5 | 10 | more policy improvement per FL round |
| PPO | batch_size | 64 | min(256, n_steps) | stabler PPO updates |
| PPO | ent_coef | 0.0 (both) | 0.01 / 0.005 | avoid action-distribution collapse after averaging |
| PPO | clip_range_vf | — | 0.2 | clip value head too |
| PPO | target_kl | — | 0.05 | early-stop when local policy drifts too far from FedAvg init in one round |
| A2C | learning_rate | 7e-4 (both) | 7e-4 / 3e-4 | shrink LR when continuing |
| A2C | n_steps | 5 | **5** *(reverted)* | first pass bumped to 20 + ent_coef=0.01 — that under-converged A2C in 30k local timesteps and regressed federated A2C from ~0.74 to **0.62**; reverted to proven config, kept only the continuing-LR shrink |
| A2C | gae_lambda | 1.0 | 1.0 | reverted with above |
| A2C | ent_coef | 0.0 | 0.0 | reverted with above |

## 5. Personalized FL+RL evaluation

`federated/drl_gateway/evaluate.py` has a `local_finetune_timesteps`
argument: when set, each client briefly fine-tunes the FedAvg (or
cluster) policy on its own train split before the deterministic val
rollout. The FedAvg / cluster contract upstream is unchanged — the
per-client fine-tunes are only used for metric reporting.

`run_training_loop(..., drl_personalize_finetune_timesteps=T)` plumbs the
budget end-to-end, and the `--drl-personalize-finetune-timesteps T` CLI
flag exposes it on `federated/scripts/run_hfl_training.py`. The filename
suffix `pft<T>` keeps separate budgets from colliding in
`federated/reports/`.

The first-pass DQN personalization (tau=0.005, lr=2e-4, gradient_steps=2)
did **not** move metrics in 3k fine-tune steps because the target network
barely shifts in that budget. The personalization-time DQN constructor
now uses an aggressive adapter preset (hard target updates every 200
steps, lr=1e-3, 4 gradient steps per env step) so a few thousand local
env steps actually pull the Q-values toward the client's data.

## 6. Re-running the federated DRL track

`federated/scripts/run_phase4_federated_drl_improvements.py` runs the
tuned presets across DQN/PPO/A2C with **profile clustering on by
default** (the headline lever) and optionally ablates personalization
budgets and cluster strategies.

### Default headline sweep (GPU, 3 algos × 1 cluster × 1 personalize ≈ same wall time as one of your previous runs × 3)

```bash
python federated/scripts/run_phase4_federated_drl_improvements.py \
    --algos drl_dqn drl_ppo drl_a2c \
    --rounds 3 --local-timesteps 30000 \
    --drl-eval-episodes 8
```

### Cluster vs no-cluster ablation (doubles wall time)

```bash
python federated/scripts/run_phase4_federated_drl_improvements.py \
    --algos drl_dqn drl_ppo drl_a2c \
    --cluster-strategies none profile \
    --rounds 3 --local-timesteps 30000 \
    --drl-eval-episodes 8
```

### Add personalization on top of clustering

```bash
python federated/scripts/run_phase4_federated_drl_improvements.py \
    --algos drl_dqn drl_ppo drl_a2c \
    --cluster-strategies profile \
    --personalize-timesteps 0 3000 \
    --rounds 3 --local-timesteps 30000 \
    --drl-eval-episodes 8
```

Each combination writes its own HFL JSON to `federated/reports/` (tagged
`_clprofile_pft<T>_…` to avoid collisions); the combined summary lands
at:

- `reports/phase4/federated_drl_improvements_summary.json`
- `reports/phase4/federated_drl_improvements_summary.md`

### Reproducing single-algo runs through the existing CLI

```bash
# DQN with profile clustering AND personalization on top of the new presets
python federated/scripts/run_hfl_training.py --local-model drl_dqn \
    --aggregator fedavg --modes realistic --rounds 3 \
    --drl-local-timesteps 30000 \
    --cluster-strategy profile \
    --drl-personalize-finetune-timesteps 3000

# PPO and A2C with profile clustering
python federated/scripts/run_hfl_training.py --local-model drl_ppo \
    --aggregator fedavg --modes realistic --rounds 3 \
    --drl-local-timesteps 30000 \
    --cluster-strategy profile

python federated/scripts/run_hfl_training.py --local-model drl_a2c \
    --aggregator fedavg --modes realistic --rounds 3 \
    --drl-local-timesteps 30000 \
    --cluster-strategy profile
```

## 7. Validation

`federated/tests/test_fl_drl_improvements.py` covers the wiring:

- `TestImprovementTag` — verifies that the `pft<ts>` and `clprofile`
  suffixes are emitted under the right conditions (DRL personalization
  budget > 0 → `pft`; clustering on → `clprofile` for both supervised
  and DRL local models) so report filenames don't collide across
  improvement combos.
- `TestClassificationMetricsHelper` — sanity-checks the count-based
  metrics helper on empty and perfect-classifier inputs.
- `TestPersonalizationValidation` — verifies that
  `evaluate_sb3_fedavg_policy_on_clients` raises `ValueError` when the
  personalization budget is requested without a train-data dict and on
  unknown algorithm names. These run without `stable_baselines3` because
  validation is performed before the SB3 import.
- `TestDrlClusterStrategyAcceptedForDrl` — guards against the
  supervised-only `cluster_strategy` rejection coming back in a future
  refactor.
- `TestPerAlgoConstructors` — smoke-builds DQN/PPO/A2C with the new
  Phase-4 preset keyword sets *and* the aggressive personalization-time
  DQN config so any SB3 API drift surfaces immediately; skipped
  automatically when SB3 is not importable.

The non-SB3 tests pass locally:

```text
Ran 10 tests in 0.008s
OK
```

Quality (macro-F1 / weighted-F1) numbers from a full GPU re-run will be
appended to `reports/phase4/final_improvement_results.md` once available.
