"""Lock in the IoTEnv observation-shape invariant that ``run_centralized_drl``
relies on.

The bug fixed in 2026-06-04 was: training pooled an N-device gateway and
the env produced a (window*features + N + 1)-dim observation, while
per-client eval used a single-device gateway and produced
(window*features + 1 + 1) — a 4-dim mismatch with N=5. SB3.predict
correctly raised ``ValueError: Unexpected observation shape``.

The fix is to build the eval env with
``federated_device_oh_pad = len(client_ids)`` and the right
``federated_client_slot``. This test confirms:

1. With N devices, the unpadded train env's observation has the same
   shape as a *single*-device eval env that's padded to N.
2. The slot bit is set correctly at the requested position.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from federated.drl_gateway.env import IoTEnv, build_gateway_pool


def _toy_device_frame(n_rows: int = 64, n_features: int = 4, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cols = {f"f{i}": rng.standard_normal(n_rows).astype(np.float32) for i in range(n_features)}
    cols["label"] = (rng.random(n_rows) > 0.4).astype(np.int32)
    return pd.DataFrame(cols)


class TestIoTEnvObservationShapeContract(unittest.TestCase):
    def setUp(self) -> None:
        self.feature_cols = ["f0", "f1", "f2", "f3"]
        self.window = 10
        # Five toy devices -> mirrors run_centralized_drl on the
        # ``realistic_balanced`` cohort.
        self.client_ids = [f"dev_{i}" for i in range(5)]
        self.train_data = {
            cid: _toy_device_frame(seed=i) for i, cid in enumerate(self.client_ids)
        }
        self.device_meta = {
            cid: {"name": f"D{i}", "attack_prob": 0.5}
            for i, cid in enumerate(self.client_ids)
        }

    def _train_env_obs_dim(self) -> int:
        _devs, gw = build_gateway_pool(
            self.train_data, self.client_ids, self.device_meta, weighted=False
        )
        env = IoTEnv(
            gw,
            window_size=self.window,
            max_steps=200,
            feature_cols=self.feature_cols,
        )
        return int(env.observation_space.shape[0])

    def _eval_env_obs_dim(self, *, padded: bool) -> int:
        # Single-device eval gateway.
        cid = self.client_ids[2]
        single = {cid: self.train_data[cid]}
        single_meta = {cid: self.device_meta[cid]}
        _devs, gw = build_gateway_pool(single, [cid], single_meta, weighted=False)
        kwargs = dict(
            window_size=self.window,
            max_steps=200,
            feature_cols=self.feature_cols,
        )
        if padded:
            kwargs.update(
                federated_device_oh_pad=len(self.client_ids),
                federated_client_slot=2,
            )
        env = IoTEnv(gw, **kwargs)
        return int(env.observation_space.shape[0])

    def test_unpadded_eval_env_mismatches_train_env(self) -> None:
        # This is the BUG: without padding, the eval env's obs shape is
        # smaller than the train env's, exactly the failure observed in
        # the 2026-06-04 Kaggle run.
        train_dim = self._train_env_obs_dim()
        unpadded_dim = self._eval_env_obs_dim(padded=False)
        self.assertGreater(train_dim, unpadded_dim)
        # window*features + n_devices + 1 vs window*features + 1 + 1.
        # Difference must equal n_devices - 1.
        self.assertEqual(train_dim - unpadded_dim, len(self.client_ids) - 1)

    def test_padded_eval_env_matches_train_env(self) -> None:
        # The FIX: padding the eval env to ``len(client_ids)`` slots
        # makes it shape-compatible with the trained policy.
        train_dim = self._train_env_obs_dim()
        padded_dim = self._eval_env_obs_dim(padded=True)
        self.assertEqual(train_dim, padded_dim)

    def test_padded_eval_one_hot_is_at_requested_slot(self) -> None:
        cid = self.client_ids[2]
        single = {cid: self.train_data[cid]}
        single_meta = {cid: self.device_meta[cid]}
        _devs, gw = build_gateway_pool(single, [cid], single_meta, weighted=False)
        env = IoTEnv(
            gw,
            window_size=self.window,
            max_steps=200,
            feature_cols=self.feature_cols,
            federated_device_oh_pad=len(self.client_ids),
            federated_client_slot=2,
        )
        obs, _info = env.reset(seed=0)
        # Observation layout: window*features then dev_oh (5-wide) then fill_ratio (1).
        oh_start = self.window * len(self.feature_cols)
        oh = obs[oh_start : oh_start + len(self.client_ids)]
        # Only slot 2 may be hot.
        self.assertEqual(int(oh[2]), 1)
        self.assertEqual(int(oh.sum()), 1)


if __name__ == "__main__":
    unittest.main()
