"""kappa rises by collapsing labels, not by changing the client pool."""

from __future__ import annotations

import unittest

import pandas as pd

from federated.skew import (
    cohort_kappa,
    collapse_schedule,
    smallest_kappa_at_zero_specificity,
)


def _frame(label: int, n: int, flip: int = 0) -> pd.DataFrame:
    labels = [label] * n
    for i in range(flip):
        labels[i] = 1 - label
    return pd.DataFrame({"label": labels, "a": range(n)})


class SkewTests(unittest.TestCase):
    def test_kappa_is_single_class_mass(self) -> None:
        frames = {
            "single": _frame(1, 3),
            "mixed": _frame(1, 4, flip=2),
        }
        stats = cohort_kappa(frames)
        self.assertAlmostEqual(stats["kappa"], 3 / 7)

    def test_schedule_keeps_ids_and_raises_kappa(self) -> None:
        frames = {
            "big": _frame(0, 10, flip=4),
            "small": _frame(1, 4, flip=1),
            "already": _frame(1, 6),
        }
        levels = collapse_schedule(frames)
        self.assertEqual(levels[0]["collapsed_client_ids"], [])
        self.assertEqual(levels[1]["collapsed_client_ids"], ["small"])
        self.assertEqual(levels[2]["collapsed_client_ids"], ["small", "big"])
        for level in levels:
            self.assertEqual(level["client_ids"], ["big", "small", "already"])
        kappas = [level["kappa"] for level in levels]
        self.assertLess(kappas[0], kappas[1])
        self.assertLess(kappas[1], kappas[2])
        self.assertEqual(kappas[2], 1.0)

    def test_threshold_is_the_smallest_kappa_where_every_seed_is_zero(self) -> None:
        rows = [
            {"kappa": 0.2, "seed": 0, "specificity": 0.4},
            {"kappa": 0.2, "seed": 1, "specificity": 0.1},
            {"kappa": 0.8, "seed": 0, "specificity": 0.0},
            {"kappa": 0.8, "seed": 1, "specificity": 0.0},
        ]
        found = smallest_kappa_at_zero_specificity(rows)
        self.assertEqual(found["smallest_kappa_specificity_zero"], 0.8)

    def test_one_surviving_seed_is_not_a_zero_threshold(self) -> None:
        rows = [
            {"kappa": 0.8, "seed": 0, "specificity": 0.0},
            {"kappa": 0.8, "seed": 1, "specificity": 0.2},
        ]
        found = smallest_kappa_at_zero_specificity(rows)
        self.assertIsNone(found["smallest_kappa_specificity_zero"])


if __name__ == "__main__":
    unittest.main()
