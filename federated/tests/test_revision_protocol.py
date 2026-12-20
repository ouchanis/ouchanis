"""Revision-protocol helpers. No training."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from federated.revision_protocol import (
    REVISION_CENTRAL_TIMESTEPS,
    REVISION_FED_ROUNDS,
    REVISION_SEEDS,
    SAFETY_METRIC_KEYS,
    apply_central_revision,
    apply_federated_revision,
    mean_ci95,
    resolve_seeds,
    safety_block,
    summarize_records,
    true_negative_curve,
)


class RevisionProtocolTests(unittest.TestCase):
    def test_interval_includes_raw_values(self) -> None:
        stats = mean_ci95([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(stats["n"], 5)
        self.assertAlmostEqual(stats["mean"], 3.0)
        self.assertEqual(stats["values"], [1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertLess(stats["ci95_low"], 3.0)
        self.assertGreater(stats["ci95_high"], 3.0)

    def test_single_value_has_no_interval(self) -> None:
        stats = mean_ci95([0.75])
        self.assertEqual(stats["n"], 1)
        self.assertIsNone(stats["ci95_low"])
        self.assertEqual(stats["values"], [0.75])

    def test_curve_keeps_only_logged_rounds(self) -> None:
        curve = true_negative_curve(
            [
                {"round_idx": 1, "pooled_test_counts": {"tp": 3, "tn": 0, "fp": 4, "fn": 1, "n_decisions": 8}},
                {"round_idx": 2},
                {"round_idx": 3, "pooled_test_counts": {"tp": 3, "tn": 2, "fp": 2, "fn": 1, "n_decisions": 8}},
            ]
        )
        self.assertEqual([row["round_idx"] for row in curve], [1, 3])
        self.assertEqual(curve[0]["tn"], 0)
        self.assertEqual(curve[1]["tn"], 2)

    def test_revision_seeds_without_overriding_explicit_rounds(self) -> None:
        args = SimpleNamespace(
            revision_protocol=True,
            seeds=None,
            seed=42,
            rounds=7,
            drl_local_timesteps=20_000,
            drl_window_size=10,
            log_round_counts=False,
        )
        apply_federated_revision(args, plain_fedavg=True, argv=["--rounds", "7"])
        self.assertEqual(args.rounds, 7)
        self.assertEqual(args.drl_local_timesteps, 50_000)
        self.assertTrue(args.log_round_counts)
        self.assertTrue(args.log_state_dependence)
        self.assertEqual(resolve_seeds(args), list(REVISION_SEEDS))

    def test_central_revision_shares_one_step_budget(self) -> None:
        args = SimpleNamespace(
            revision_protocol=True,
            seeds=[42],
            window=10,
            timesteps=None,
            dqn_timesteps=1_000_000,
            ppo_timesteps=750_000,
            a2c_timesteps=750_000,
        )
        apply_central_revision(args, argv=[])
        self.assertEqual(args.seeds, list(REVISION_SEEDS))
        self.assertEqual(args.timesteps, REVISION_CENTRAL_TIMESTEPS)
        self.assertEqual(args.ppo_timesteps, args.dqn_timesteps)
        self.assertEqual(args.a2c_timesteps, args.dqn_timesteps)

    def test_federated_revision_round_count(self) -> None:
        args = SimpleNamespace(
            revision_protocol=True,
            seeds=None,
            seed=42,
            rounds=2,
            drl_local_timesteps=20_000,
            drl_window_size=10,
            log_round_counts=False,
        )
        apply_federated_revision(args, plain_fedavg=False, argv=[])
        self.assertEqual(args.rounds, REVISION_FED_ROUNDS)
        self.assertFalse(args.log_round_counts)

    def test_safety_headline_keeps_macro_f1_out_of_the_lead(self) -> None:
        summary = {
            "micro_test_specificity": 0.0,
            "micro_test_recall": 1.0,
            "micro_test_balanced_accuracy": 0.5,
            "micro_test_f1": 0.75,
            "micro_test_mcc": -0.02,
            "macro_test_f1": 0.4,
        }
        clients = [{"client_id": "a", "tp": 3, "tn": 0, "fp": 1, "fn": 0}]
        block = safety_block(summary, clients)
        self.assertEqual(list(SAFETY_METRIC_KEYS), [
            "micro_test_specificity",
            "micro_test_recall",
            "micro_test_balanced_accuracy",
            "micro_test_f1",
            "micro_test_mcc",
        ])
        self.assertEqual(block["macro_test_f1_role"], "not_safety_headline")
        self.assertEqual(block["per_client_confusion"], [
            {"client_id": "a", "tp": 3, "tn": 0, "fp": 1, "fn": 0},
        ])
        aggregate = summarize_records(
            [{"seed": 0, "summary": summary, "per_client": clients}],
            SAFETY_METRIC_KEYS,
        )
        self.assertEqual(aggregate["safety_headline"], list(SAFETY_METRIC_KEYS))
        self.assertEqual(aggregate["per_client_confusion_by_seed"][0]["clients"][0]["fp"], 1)


if __name__ == "__main__":
    unittest.main()
