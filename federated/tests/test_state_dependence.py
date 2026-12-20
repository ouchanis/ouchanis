"""State dependence is a fraction, and the probe does not move between calls."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from federated.drl_gateway.state_dependence import (
    build_probe_observations,
    dependence_summary,
    state_dependence,
    state_dependence_curve,
)


class StateDependenceTests(unittest.TestCase):
    def test_constant_action_has_zero_dependence(self) -> None:
        row = state_dependence([1, 1, 1, 1])
        self.assertEqual(row["state_dependence"], 0.0)
        self.assertEqual(row["modal_action"], 1)
        self.assertEqual(row["n_probe"], 4)

    def test_split_actions_are_half(self) -> None:
        row = state_dependence([0, 1, 0, 1])
        self.assertEqual(row["state_dependence"], 0.5)
        self.assertEqual(row["modal_action"], 0)

    def test_empty_probe_has_no_dependence(self) -> None:
        row = state_dependence([])
        self.assertIsNone(row["state_dependence"])
        self.assertEqual(row["n_probe"], 0)

    def test_summary_splits_single_class_from_mixed(self) -> None:
        summary = dependence_summary(
            [
                {"single_class": True, "state_dependence": 0.0},
                {"single_class": True, "state_dependence": 0.2},
                {"single_class": False, "state_dependence": 0.5},
            ]
        )
        self.assertEqual(summary["n_single_class"], 2)
        self.assertEqual(summary["n_mixed"], 1)
        self.assertAlmostEqual(summary["single_class_mean"], 0.1)
        self.assertAlmostEqual(summary["mixed_mean"], 0.5)

    def test_curve_skips_rounds_without_a_probe(self) -> None:
        curve = state_dependence_curve(
            [
                {"round_idx": 1, "state_dependence_summary": {"single_class_mean": 0.0}},
                {"round_idx": 2},
            ]
        )
        self.assertEqual([row["round_idx"] for row in curve], [1])
        self.assertEqual(curve[0]["single_class_mean"], 0.0)

    def test_probe_is_fixed_and_includes_a_one_flow_prefix(self) -> None:
        frame = pd.DataFrame(
            {
                "a": np.arange(40, dtype=np.float32),
                "b": np.arange(40, dtype=np.float32) * 0.5,
                "label": [0] * 40,
            }
        )
        first = build_probe_observations(
            frame, ["a", "b"], window_size=10, client_slot=1, n_slots=3, n_probe=4
        )
        second = build_probe_observations(
            frame, ["a", "b"], window_size=10, client_slot=1, n_slots=3, n_probe=4
        )
        self.assertEqual(first.shape, (5, 10 * 2 + 3 + 1))
        self.assertTrue(np.array_equal(first, second))
        self.assertAlmostEqual(float(first[-1, -1]), 0.1, places=6)
        self.assertAlmostEqual(float(first[0, -1]), 1.0, places=6)
        self.assertEqual(float(first[0, 20 + 1]), 1.0)


if __name__ == "__main__":
    unittest.main()
