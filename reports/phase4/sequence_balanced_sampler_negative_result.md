# Phase 4 negative result — class-balanced sampler on sequence trainers

**Status:** removed from code. Documented here so the experiment is not
reintroduced without addressing the conflict described below.

## What was tried

`federated/client/local_trainer.py` was extended (briefly, before being
reverted) with a per-client `torch.utils.data.WeightedRandomSampler`
configured with inverse class-frequency weights, enabled only for the
sequence local trainers (`lstm`, `gru`). The intent was to fight the
per-IP non-IID class skew that produces the federated-LSTM failure
mode where weighted F1 drops below macro F1.

## Why it failed

The supervised local trainer **already** corrects for class imbalance
inside the loss::

    BCEWithLogitsLoss(pos_weight = neg_count / pos_count)

For an imbalanced client this `pos_weight` can take values like 0.05
(95 % positive client) or 20.0 (5 % positive client). The
`WeightedRandomSampler` independently rebalances each batch toward
50/50. When both are active, the corrections compose multiplicatively:
positives are over-represented in the batch *and* their per-sample loss
is rescaled, which pushes the gradient hard in whichever direction the
sampler resampled. On non-IID partitions different clients push in
opposite directions; FedAvg averages them and the global model
collapses to a degenerate solution.

## Empirical evidence (Kaggle T4, seed 42, 15 rounds, 2 local epochs)

With sampler **enabled**:

| Local model | Mode             | Macro F1 | Weighted F1 |
|-------------|------------------|---------:|------------:|
| LSTM        | controlled       | 0.9781   | 0.9781      |
| LSTM        | semi_controlled  | 0.5711   | 0.2823      |
| LSTM        | realistic        | 0.3499   | 0.2278      |
| GRU         | controlled       | 0.9753   | 0.9753      |
| GRU         | semi_controlled  | 0.5685   | 0.2835      |
| GRU         | realistic        | 0.4592   | 0.3013      |

Note that the `controlled` mode (single, ~balanced client) is fine
because `pos_weight ≈ 1.0` makes the double-correction harmless. The
failure mode appears exactly where the cohort becomes heterogeneous.

For comparison, the previous LSTM run (no sampler, 5 rounds) achieved
macro F1 0.7002 / weighted F1 0.6111 on `realistic` — better in both
metrics than any sampler-enabled run.

## Mitigations that were retained

- Gradient clipping (max-norm 1.0) — uncontroversial RNN stabiliser,
  no interaction with `pos_weight`.
- Auto-bumped default rounds 5 → 15 for sequence trainers — gives the
  recurrent block enough cross-client iterations.

## If the sampler is ever revisited

Two viable formulations would avoid the conflict:

1. **Disable `pos_weight` when the sampler is on.** Set
   `pos_weight = 1.0` whenever the sampler oversamples to 50/50.
2. **Keep both, but cap each correction.** Cap `pos_weight` to
   `[0.5, 2.0]` and cap sampler imbalance to `[0.7, 1.4]`.

Neither is currently implemented. The simpler path — which we chose —
is to rely on the loss-level correction only.
