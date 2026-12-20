"""Sliding-window sequence helper tests."""

from __future__ import annotations

import unittest

import numpy as np

from federated.client.sequences import rows_to_supervised_sequences
from federated.client.local_trainer import clamp_pos_weight


class TestRowsToSupervisedSequences(unittest.TestCase):
    def test_shape_and_last_label(self) -> None:
        X = np.arange(12, dtype=np.float32).reshape(4, 3)
        y = np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32)
        Xs, ys = rows_to_supervised_sequences(X, y, seq_len=2)
        self.assertEqual(Xs.shape, (3, 2, 3))
        self.assertEqual(ys.tolist(), [1.0, 0.0, 1.0])


class TestClampPosWeight(unittest.TestCase):
    def test_no_cap_preserves_value(self) -> None:
        self.assertEqual(clamp_pos_weight(12.5, None), (12.5, False))

    def test_clamps_low_and_high(self) -> None:
        self.assertEqual(clamp_pos_weight(0.01, (0.25, 4.0)), (0.25, True))
        self.assertEqual(clamp_pos_weight(10.0, (0.25, 4.0)), (4.0, True))
        self.assertEqual(clamp_pos_weight(2.0, (0.25, 4.0)), (2.0, False))


if __name__ == "__main__":
    unittest.main()
