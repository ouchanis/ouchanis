"""Phase-5 single-class client mitigation tests.

Locks in two structural fixes for the realistic per-IP partition:

- ``select_useful_clients(mode='realistic_balanced')`` caps single-class
  clients at ``one_class_to_mixed_ratio * n_mixed_kept`` so the cohort
  doesn't get dominated by degenerate-policy clients.
- :func:`federated.client.local_drl_fedavg.build_minority_augmented_train_data`
  produces a stratified augmentation frame with the *opposite* class
  oversampled when the focal client is single-class, so the SB3 agent
  actually sees both classes during local training.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from federated.client.local_drl_fedavg import (
    build_minority_augmented_train_data,
)
from federated.orchestration.hfl_simulation import (
    _improvement_tag,
    select_useful_clients,
)


class TestBalancedSelection(unittest.TestCase):
    def setUp(self) -> None:
        self.all_clients = {
            "mal_big": pd.DataFrame({"label": [1] * 800}),
            "mal_med": pd.DataFrame({"label": [1] * 400}),
            "mal_small": pd.DataFrame({"label": [1] * 200}),
            "ben_only": pd.DataFrame({"label": [0] * 300}),
            "mixed_balanced": pd.DataFrame({"label": [1] * 100 + [0] * 100}),
            "mixed_skew": pd.DataFrame({"label": [1] * 90 + [0] * 10}),
        }

    def test_realistic_balanced_caps_one_class_clients(self) -> None:
        sel = select_useful_clients(
            self.all_clients,
            max_clients=8,
            mode="realistic_balanced",
            one_class_to_mixed_ratio=1.0,
        )
        # 2 mixed → cap of 2 one-class (split 1 mal + 1 ben).
        n_mixed = sum(
            1 for cid in sel if cid in {"mixed_balanced", "mixed_skew"}
        )
        n_one_class = len(sel) - n_mixed
        self.assertEqual(n_mixed, 2, msg=f"expected 2 mixed, got {sel!r}")
        self.assertLessEqual(
            n_one_class,
            int(np.ceil(1.0 * n_mixed)),
            msg=f"one-class clients exceed cap: {sel!r}",
        )

    def test_realistic_balanced_zero_ratio_drops_all_one_class(self) -> None:
        sel = select_useful_clients(
            self.all_clients,
            max_clients=8,
            mode="realistic_balanced",
            one_class_to_mixed_ratio=0.0,
        )
        self.assertEqual(set(sel), {"mixed_balanced", "mixed_skew"})

    def test_realistic_unbalanced_keeps_all_one_class(self) -> None:
        # The legacy "realistic" mode does NOT cap, so the new fix must not
        # silently change its output.
        sel = select_useful_clients(
            self.all_clients,
            max_clients=8,
            mode="realistic",
        )
        self.assertEqual(len(sel), 6)
        self.assertIn("mal_big", sel)
        self.assertIn("ben_only", sel)


class TestMinorityAugmentation(unittest.TestCase):
    def test_returns_none_when_focal_already_balanced(self) -> None:
        focal = pd.DataFrame({
            "label": [1] * 50 + [0] * 50,
            "f0": np.arange(100, dtype=np.float32),
        })
        pool = {
            "X": pd.DataFrame({
                "label": [0] * 50,
                "f0": np.arange(50, dtype=np.float32),
            }),
        }
        out = build_minority_augmented_train_data(
            focal_client_id="F",
            focal_df=focal,
            augment_train_pool=pool,
            target_minority_frac=0.4,
        )
        self.assertIsNone(out)

    def test_returns_balanced_augmentation_for_one_class_focal(self) -> None:
        # Focal is 100% positive; the minority class is the negative class.
        focal = pd.DataFrame({
            "label": [1] * 200,
            "f0": np.arange(200, dtype=np.float32),
        })
        pool = {
            "X": pd.DataFrame({
                "label": [1] * 100 + [0] * 100,
                "f0": np.arange(200, dtype=np.float32) + 1000,
            }),
            "Y": pd.DataFrame({
                "label": [0] * 200,
                "f0": np.arange(200, dtype=np.float32) + 2000,
            }),
        }
        out = build_minority_augmented_train_data(
            focal_client_id="F",
            focal_df=focal,
            augment_train_pool=pool,
            target_minority_frac=0.4,
            max_augment_rows=200,
            seed=0,
        )
        self.assertIsNotNone(out)
        assert out is not None  # for type checker
        self.assertGreater(len(out), 0)
        # The minority class for the focal client is class 0 (benign).
        # ``minority_share = target_minority_frac = 0.4`` → out has
        # ~40% benign rows.
        benign_frac = float((out["label"] == 0).mean())
        self.assertGreater(benign_frac, 0.2)
        self.assertLess(benign_frac, 0.6)

    def test_returns_none_when_pool_lacks_minority(self) -> None:
        focal = pd.DataFrame({
            "label": [1] * 200,
            "f0": np.arange(200, dtype=np.float32),
        })
        # Pool only has positive-label rows, same class as focal — cannot help.
        pool = {
            "X": pd.DataFrame({"label": [1] * 100, "f0": np.zeros(100)}),
        }
        out = build_minority_augmented_train_data(
            focal_client_id="F",
            focal_df=focal,
            augment_train_pool=pool,
            target_minority_frac=0.4,
        )
        self.assertIsNone(out)


class TestImprovementTagPhase5(unittest.TestCase):
    def test_augment_tag_only_for_drl(self) -> None:
        self.assertEqual(
            _improvement_tag(
                local_model="lstm",
                drl_augment_target_minority_frac=0.4,
            ),
            "",
        )

    def test_augment_tag_emitted_for_drl(self) -> None:
        self.assertIn(
            "augm",
            _improvement_tag(
                local_model="drl_dqn",
                drl_augment_target_minority_frac=0.4,
            ),
        )

    def test_balanced_selection_tag_emitted(self) -> None:
        self.assertIn(
            "balsel",
            _improvement_tag(
                local_model="drl_dqn",
                selection_mode="realistic_balanced",
            ),
        )


if __name__ == "__main__":
    unittest.main()
