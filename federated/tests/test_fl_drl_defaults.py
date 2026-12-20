"""Tests for federated DRL default helpers."""

from __future__ import annotations

import unittest

from federated.drl_gateway.fl_dqn_defaults import sb3_algo_from_local_model


class TestSb3AlgoFromLocalModel(unittest.TestCase):
    def test_maps(self) -> None:
        self.assertEqual(sb3_algo_from_local_model("drl_dqn"), "DQN")
        self.assertEqual(sb3_algo_from_local_model("DRL_PPO"), "PPO")
        self.assertEqual(sb3_algo_from_local_model(" drl_a2c "), "A2C")

    def test_bad_raises(self) -> None:
        with self.assertRaises(ValueError):
            sb3_algo_from_local_model("mlp")


if __name__ == "__main__":
    unittest.main()
