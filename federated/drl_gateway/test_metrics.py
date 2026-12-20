"""Unit tests for DRL gateway reward shaping and classification metrics (stdlib only)."""

from __future__ import annotations

import unittest

import pandas as pd

from federated.drl_gateway.env import (
    Gateway,
    GatewayRewardConfig,
    IoTDevice,
    IoTEnv,
    resolve_guard,
)
from federated.drl_gateway.evaluate import classification_metrics_from_counts


class TestClassificationMetrics(unittest.TestCase):
    def test_perfect(self):
        m = classification_metrics_from_counts({"TP": 2, "TN": 3, "FP": 0, "FN": 0})
        self.assertEqual(m["accuracy"], 1.0)
        self.assertEqual(m["fpr"], 0.0)

    def test_fpr(self):
        m = classification_metrics_from_counts({"TP": 0, "TN": 8, "FP": 2, "FN": 0})
        self.assertAlmostEqual(m["fpr"], 0.2)


class TestCompositeReward(unittest.TestCase):
    def _tiny_env(self, labels: list[int], **env_kw):
        rows = [{"a": float(i), "b": 0.0, "label": int(lbl)} for i, lbl in enumerate(labels)]
        df = pd.DataFrame(rows)
        dev = IoTDevice("1.1.1.1", df, name="d0", attack_prob=0.5)
        gw = Gateway([dev], weighted=False)
        kw = dict(window_size=3, max_steps=500, min_observe=1, feature_cols=["a", "b"])
        kw.update(env_kw)
        return IoTEnv(gw, **kw)

    def test_tn_reward(self):
        cfg = GatewayRewardConfig(
            correct_reward=5.0,
            false_positive_penalty=1.0,
            false_negative_penalty=9.0,
            observe_cost=0.5,
        )
        env = self._tiny_env([0, 0, 0, 0, 0], reward_config=cfg)
        env.reset(seed=0)
        for _ in range(2):
            _obs, r, _t, _tr, _info = env.step(2)
            self.assertEqual(r, -0.5)
        _obs, r, _t, _tr, info = env.step(0)
        self.assertEqual(info.get("classification"), "TN")
        self.assertEqual(r, 5.0)

    def test_fp_penalty(self):
        cfg = GatewayRewardConfig(
            correct_reward=1.0,
            false_positive_penalty=3.0,
            false_negative_penalty=1.0,
            observe_cost=0.1,
        )
        env = self._tiny_env([0, 0, 0, 0, 0], reward_config=cfg)
        env.reset(seed=0)
        for _ in range(2):
            env.step(2)
        _obs, r, _t, _tr, info = env.step(1)
        self.assertEqual(info.get("classification"), "FP")
        self.assertEqual(r, -3.0)
        self.assertEqual(info.get("n_observe_before_decision"), 2)

    def test_observe_count_before_decision(self):
        env = self._tiny_env([0, 0, 0, 0, 0], reward_config=GatewayRewardConfig())
        env.reset(seed=0)
        env.step(2)
        env.step(2)
        _obs, _r, _t, _tr, info = env.step(0)
        self.assertEqual(info.get("n_observe_before_decision"), 2)
        self.assertEqual(info.get("n_learned_observe_before_decision"), 2)
        self.assertEqual(info.get("n_guard_blocked_before_decision"), 0)

    def test_blocked_terminal_is_not_a_decision(self):
        cfg = GatewayRewardConfig(observe_cost=0.1)
        env = self._tiny_env([0, 0, 0, 0, 0, 0], reward_config=cfg, min_observe=3)
        env.reset(seed=0)
        _obs, reward, _t, _tr, info = env.step(0)
        self.assertTrue(info["guard_blocked"])
        self.assertEqual(info["attempted_action"], 0)
        self.assertEqual(info["executed_action"], 2)
        self.assertEqual(info["guard_step"], "blocked_terminal")
        self.assertNotIn("classification", info)
        self.assertEqual(reward, -0.1)
        self.assertEqual(info["blocked_terminal_reward"], -0.1)
        _obs, reward, _t, _tr, info = env.step(1)
        self.assertEqual(info["guard_step"], "blocked_terminal")
        self.assertEqual(info["attempted_action"], 1)
        self.assertNotIn("classification", info)
        _obs, reward, _t, _tr, info = env.step(0)
        self.assertEqual(info["guard_step"], "accepted_decision")
        self.assertEqual(info["classification"], "TN")
        self.assertEqual(info["n_guard_blocked_before_decision"], 2)
        self.assertEqual(reward, cfg.correct_reward)

    def test_pre_guard_observe_is_not_a_blocked_terminal(self):
        env = self._tiny_env([1, 1, 1, 1, 1, 1], min_observe=3)
        env.reset(seed=0)
        _obs, _r, _t, _tr, info = env.step(2)
        self.assertEqual(info["guard_step"], "observe_while_guard_closed")
        self.assertFalse(info["guard_blocked"])
        self.assertNotIn("classification", info)

    def test_resolve_guard_kinds(self):
        self.assertEqual(resolve_guard(0, 1, 3), (2, "blocked_terminal"))
        self.assertEqual(resolve_guard(2, 1, 3), (2, "observe_while_guard_closed"))
        self.assertEqual(resolve_guard(2, 3, 3), (2, "observe_after_guard_open"))
        self.assertEqual(resolve_guard(1, 3, 3), (1, "accepted_decision"))


if __name__ == "__main__":
    unittest.main()
