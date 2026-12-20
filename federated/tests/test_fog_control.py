"""Two fogs, disjoint clients, and a gap that can refuse a hierarchical claim."""

from __future__ import annotations

import unittest

import pandas as pd

from federated.fog_control import (
    aggregate_claims,
    hierarchical_claim,
    pooled_frame,
    require_disjoint_fogs,
    specificity_gap,
)


class FogControlTests(unittest.TestCase):
    def test_two_fogs_are_a_partition(self) -> None:
        fog_map = require_disjoint_fogs(["c", "a", "b", "d"], 2)
        members = [client for group in fog_map.values() for client in group]
        self.assertEqual(sorted(members), ["a", "b", "c", "d"])
        self.assertEqual(len(set(members)), 4)

    def test_one_fog_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            require_disjoint_fogs(["a", "b"], 1)

    def test_pool_concatenates_only_its_members(self) -> None:
        frames = {
            "a": pd.DataFrame({"label": [0, 1]}),
            "b": pd.DataFrame({"label": [1]}),
            "c": pd.DataFrame({"label": [0, 0, 0]}),
        }
        pooled = pooled_frame(frames, ["a", "b"])
        self.assertEqual(len(pooled), 3)
        self.assertEqual(int(pooled["label"].sum()), 2)

    def test_small_gap_is_not_a_hierarchical_gain(self) -> None:
        gap = specificity_gap(0.50, [0.49, 0.50])
        self.assertAlmostEqual(gap["gap"], 0.005)
        self.assertEqual(hierarchical_claim(gap["gap"]), "no_hierarchical_gain")

    def test_cloud_ahead_of_the_pools_is_the_only_positive_claim(self) -> None:
        gap = specificity_gap(0.90, [0.40, 0.50])
        self.assertEqual(hierarchical_claim(gap["gap"]), "cloud_beats_fog_pool")
        self.assertEqual(hierarchical_claim(-0.2), "fog_pool_beats_cloud")
        self.assertEqual(hierarchical_claim(None), "unmeasured")

    def test_seeds_must_agree_before_a_claim_is_kept(self) -> None:
        self.assertEqual(
            aggregate_claims(["no_hierarchical_gain", "no_hierarchical_gain"]),
            "no_hierarchical_gain",
        )
        self.assertEqual(
            aggregate_claims(["cloud_beats_fog_pool", "no_hierarchical_gain"]),
            "seeds_disagree",
        )
        self.assertEqual(aggregate_claims(["unmeasured", "cloud_beats_fog_pool"]), "unmeasured")

    def test_execute_uses_the_plan_cohort_and_every_seed(self) -> None:
        from types import SimpleNamespace

        from federated.scripts.baselines import run_fog_controls as fog

        args = SimpleNamespace(
            mode="realistic_balanced",
            max_clients=8,
            min_flows=300,
            n_fogs=2,
            seeds=[0, 1, 42],
            revision_protocol=True,
            rounds=1,
            drl_local_timesteps=8,
            device="cpu",
        )
        plan = {"client_ids": ["a", "b"], "fogs": []}
        seen = []

        def fake_load(_args):
            return ["a", "b"], {"a": None, "b": None}

        def fake_train(_args, _plan, _selected, seed, rounds, timesteps):
            seen.append((int(seed), rounds, timesteps))
            return {"seed": int(seed), "hierarchical_claim": "no_hierarchical_gain"}

        original_load = fog.load_selected
        original_train = fog._train_one_seed
        fog.load_selected = fake_load
        fog._train_one_seed = fake_train
        try:
            result = fog.execute(args, plan)
        finally:
            fog.load_selected = original_load
            fog._train_one_seed = original_train
        self.assertEqual(seen, [(0, 1, 8), (1, 1, 8), (42, 1, 8)])
        self.assertEqual(result["hierarchical_claim"], "no_hierarchical_gain")
        self.assertEqual(result["seeds"], [0, 1, 42])


if __name__ == "__main__":
    unittest.main()
