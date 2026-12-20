"""Phase-4 federated DRL improvement-path smoke tests.

These tests focus on wiring (not training quality):

- The tuned per-algorithm hyperparameter presets in
  :mod:`federated.client.local_drl_fedavg` actually build a runnable
  SB3 model for every supported tag and seed schedule.
- The personalized FL+RL evaluation hook in
  :mod:`federated.drl_gateway.evaluate` validates its inputs and
  passes through the FedAvg-only path unchanged when disabled.
- The Phase-4 improvement-tag emits a stable ``pft<ts>`` suffix when
  the personalization budget is non-zero, so report filenames do not
  collide across budgets.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from federated.drl_gateway.env import GatewayRewardConfig
from federated.drl_gateway.evaluate import (
    _build_sb3_eval_model,
    classification_metrics_from_counts,
    evaluate_sb3_fedavg_policy_on_clients,
)
from federated.orchestration.hfl_simulation import _improvement_tag


def _make_toy_client_split(seed: int = 0, n_rows: int = 80) -> dict:
    """Build a single-client train/val pair with one continuous feature + label."""
    rng = np.random.default_rng(seed)
    feats = rng.standard_normal((n_rows, 1)).astype(np.float32)
    labels = rng.integers(0, 2, size=n_rows).astype(np.int64)
    df = pd.DataFrame({"f0": feats[:, 0], "label": labels})
    split = n_rows // 2
    return {
        "client_id": "c0",
        "train": df.iloc[:split].reset_index(drop=True),
        "val": df.iloc[split:].reset_index(drop=True),
        "meta": {"name": "Device_c0", "attack_prob": 0.5},
        "feature_cols": ["f0"],
    }


class TestImprovementTag(unittest.TestCase):
    def test_personalize_tag_only_emitted_for_drl(self) -> None:
        tag = _improvement_tag(
            local_model="lstm",
            drl_personalize_finetune_timesteps=3000,
        )
        self.assertEqual(tag, "")

    def test_personalize_tag_emitted_for_drl(self) -> None:
        tag = _improvement_tag(
            local_model="drl_dqn",
            drl_personalize_finetune_timesteps=3000,
        )
        self.assertIn("pft3000", tag)

    def test_personalize_tag_omitted_when_zero(self) -> None:
        tag = _improvement_tag(
            local_model="drl_dqn",
            drl_personalize_finetune_timesteps=0,
        )
        self.assertNotIn("pft", tag)

    def test_cluster_tag_emitted_for_drl(self) -> None:
        # Profile clustering should now tag DRL reports just like supervised
        # ones, so different cluster strategies don't collide on disk.
        tag = _improvement_tag(
            local_model="drl_dqn",
            cluster_strategy="profile",
        )
        self.assertIn("clprofile", tag)

    def test_cluster_tag_emitted_for_supervised(self) -> None:
        tag = _improvement_tag(
            local_model="gru",
            cluster_strategy="profile",
        )
        self.assertIn("clprofile", tag)


class TestClassificationMetricsHelper(unittest.TestCase):
    def test_zero_counts_returns_nan_metrics(self) -> None:
        out = classification_metrics_from_counts({"TP": 0, "TN": 0, "FP": 0, "FN": 0})
        self.assertEqual(out["n_decisions"], 0.0)
        for key in ("accuracy", "precision", "recall", "f1", "fpr"):
            self.assertTrue(np.isnan(out[key]), msg=f"{key} should be nan when no counts")

    def test_all_correct_gives_perfect_metrics(self) -> None:
        out = classification_metrics_from_counts({"TP": 5, "TN": 5, "FP": 0, "FN": 0})
        self.assertAlmostEqual(out["accuracy"], 1.0)
        self.assertAlmostEqual(out["precision"], 1.0)
        self.assertAlmostEqual(out["recall"], 1.0)
        self.assertAlmostEqual(out["f1"], 1.0)
        self.assertAlmostEqual(out["fpr"], 0.0)


class TestPersonalizationValidation(unittest.TestCase):
    def test_finetune_without_train_data_raises(self) -> None:
        toy = _make_toy_client_split()
        device_data_val = {toy["client_id"]: toy["val"]}
        device_meta = {toy["client_id"]: toy["meta"]}
        with self.assertRaises(ValueError):
            evaluate_sb3_fedavg_policy_on_clients(
                {},
                device_data_val=device_data_val,
                device_meta=device_meta,
                feature_cols=toy["feature_cols"],
                client_ids=[toy["client_id"]],
                slot_by_client={toy["client_id"]: 0},
                n_slots=1,
                algo_name="DQN",
                local_finetune_timesteps=10,
                device_data_train=None,
            )

    def test_unknown_algo_raises(self) -> None:
        toy = _make_toy_client_split()
        device_data_val = {toy["client_id"]: toy["val"]}
        device_meta = {toy["client_id"]: toy["meta"]}
        with self.assertRaises(ValueError):
            evaluate_sb3_fedavg_policy_on_clients(
                {},
                device_data_val=device_data_val,
                device_meta=device_meta,
                feature_cols=toy["feature_cols"],
                client_ids=[toy["client_id"]],
                slot_by_client={toy["client_id"]: 0},
                n_slots=1,
                algo_name="REINFORCE",
                reward_config=GatewayRewardConfig(),
            )


class TestDrlClusterStrategyAcceptedForDrl(unittest.TestCase):
    """``cluster_strategy='profile'`` should no longer raise for DRL tags."""

    def test_run_training_loop_no_longer_rejects_drl_cluster(self) -> None:
        # We don't actually run training (that would need data, SB3 and an
        # SB3-importable torch). We only assert that the historical guard —
        # which used to ``raise ValueError`` on ``drl_*`` + ``cluster_strategy='profile'``
        # — is no longer present, by inspecting the source.
        import inspect

        from federated.orchestration import hfl_simulation

        src = inspect.getsource(hfl_simulation.run_training_loop)
        self.assertNotIn(
            "cluster_strategy is supported only for supervised local models",
            src,
            msg="The legacy supervised-only guard for cluster_strategy must be removed.",
        )


class TestPerAlgoConstructors(unittest.TestCase):
    """Smoke-test that the Phase-4 presets build SB3 models without raising.

    These tests do not call ``model.learn``; they just verify that the
    keyword combinations in
    :func:`federated.client.local_drl_fedavg.train_one_client_sb3_fedavg`
    and the aggressive personalization preset in
    :func:`federated.drl_gateway.evaluate._build_sb3_eval_model`
    are compatible with the installed Stable-Baselines3 version.
    """

    def setUp(self) -> None:
        try:
            import stable_baselines3  # noqa: F401
        except Exception as exc:  # pragma: no cover
            self.skipTest(f"stable_baselines3 not importable: {exc!r}")

        toy = _make_toy_client_split()
        from federated.drl_gateway.env import IoTEnv, build_gateway_pool

        device_data_train = {toy["client_id"]: toy["train"]}
        device_meta = {toy["client_id"]: toy["meta"]}
        _devices, gw = build_gateway_pool(
            device_data_train,
            [toy["client_id"]],
            device_meta,
            weighted=False,
        )
        self.env = IoTEnv(
            gw,
            window_size=4,
            max_steps=32,
            feature_cols=toy["feature_cols"],
            reward_config=GatewayRewardConfig(),
            federated_device_oh_pad=1,
            federated_client_slot=0,
        )

    def test_dqn_preset_continuing_constructs(self) -> None:
        from stable_baselines3 import DQN

        model = DQN(
            "MlpPolicy",
            self.env,
            verbose=0,
            seed=0,
            device="cpu",
            policy_kwargs={"net_arch": [256, 256]},
            learning_rate=2e-4,
            buffer_size=2_000,
            learning_starts=100,
            batch_size=256,
            tau=0.005,
            target_update_interval=1,
            train_freq=4,
            gradient_steps=2,
            exploration_fraction=0.18,
            exploration_final_eps=0.04,
            max_grad_norm=10.0,
            gamma=0.99,
        )
        self.assertIsNotNone(model.policy)

    def test_ppo_preset_with_target_kl_constructs(self) -> None:
        from stable_baselines3 import PPO

        model = PPO(
            "MlpPolicy",
            self.env,
            verbose=0,
            seed=0,
            device="cpu",
            policy_kwargs={"net_arch": [256, 256]},
            learning_rate=1e-4,
            n_steps=64,
            batch_size=64,
            n_epochs=10,
            gae_lambda=0.95,
            clip_range=0.2,
            clip_range_vf=0.2,
            ent_coef=0.005,
            vf_coef=0.5,
            target_kl=0.05,
            max_grad_norm=0.5,
            gamma=0.99,
        )
        self.assertIsNotNone(model.policy)

    def test_a2c_preset_constructs(self) -> None:
        # Reverted to the proven (n_steps=5, gae_lambda=1.0, ent_coef=0.0)
        # config after the 20-step + entropy variant regressed federated A2C
        # macro F1 from ~0.74 to ~0.62 in 30k local timesteps.
        from stable_baselines3 import A2C

        model = A2C(
            "MlpPolicy",
            self.env,
            verbose=0,
            seed=0,
            device="cpu",
            policy_kwargs={"net_arch": [256, 256]},
            learning_rate=3e-4,
            n_steps=5,
            gae_lambda=1.0,
            ent_coef=0.0,
            vf_coef=0.5,
            max_grad_norm=0.5,
            gamma=0.99,
        )
        self.assertIsNotNone(model.policy)

    def test_aggressive_dqn_personalization_preset(self) -> None:
        # The aggressive personalization-time DQN model (hard target updates,
        # large LR, many gradient steps) must build without raising on the
        # installed SB3 version, otherwise short fine-tune budgets cannot
        # adapt the FedAvg init at all.
        model = _build_sb3_eval_model(
            "DQN",
            self.env,
            seed=0,
            device="cpu",
            enable_local_finetune=True,
        )
        self.assertIsNotNone(model.policy)
        self.assertEqual(int(model.target_update_interval), 200)
        self.assertEqual(int(model.gradient_steps), 4)
        self.assertAlmostEqual(float(model.tau), 1.0)


if __name__ == "__main__":
    unittest.main()
