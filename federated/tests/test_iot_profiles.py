"""Tests for IoT client availability profiles (no dataset, no torch training)."""

from __future__ import annotations

import unittest

from federated.orchestration.iot_profiles import (
    PROFILE_ALWAYS_ON,
    PROFILE_BATTERY,
    PROFILE_MOBILE,
    PROFILE_SLEEP,
    build_iot_client_metadata,
    ensure_min_active_clients,
    sample_active_clients,
)


class TestBuildIotClientMetadata(unittest.TestCase):
    def test_eight_clients_two_per_profile_round_robin(self) -> None:
        ids = [f"192.168.1.{i}" for i in range(10, 18)]
        meta = build_iot_client_metadata(ids)
        self.assertEqual(len(meta), 8)
        profiles = [meta[cid]["profile"] for cid in sorted(ids)]
        self.assertEqual(profiles.count(PROFILE_ALWAYS_ON), 2)
        self.assertEqual(profiles.count(PROFILE_BATTERY), 2)
        self.assertEqual(profiles.count(PROFILE_SLEEP), 2)
        self.assertEqual(profiles.count(PROFILE_MOBILE), 2)

    def test_p_ranges_per_profile(self) -> None:
        ids = [f"dev_{i}" for i in range(8)]
        meta = build_iot_client_metadata(ids)
        for cid in ids:
            row = meta[cid]
            name = str(row["profile"])
            p = float(row["p_participate"])
            if name == PROFILE_ALWAYS_ON:
                self.assertEqual(p, 0.95)
            elif name == PROFILE_BATTERY:
                self.assertGreaterEqual(p, 0.50)
                self.assertLessEqual(p, 0.70)
            elif name == PROFILE_SLEEP:
                self.assertGreaterEqual(p, 0.20)
                self.assertLessEqual(p, 0.30)
            elif name == PROFILE_MOBILE:
                self.assertGreaterEqual(p, 0.10)
                self.assertLessEqual(p, 0.20)
            else:
                self.fail(f"unknown profile {name!r}")

    def test_deterministic_per_client_id(self) -> None:
        meta_a = build_iot_client_metadata(["z", "a", "b"])
        meta_b = build_iot_client_metadata(["b", "z", "a"])
        for cid in ("a", "b", "z"):
            self.assertEqual(meta_a[cid], meta_b[cid])


class TestEnsureMinActiveClients(unittest.TestCase):
    def test_noop_when_already_enough(self) -> None:
        ids = ["a", "b", "c"]
        out = ensure_min_active_clients(["a", "b"], ids, min_k=2, round_idx=1, base_seed=0)
        self.assertEqual(out, ["a", "b"])

    def test_pads_from_inactives(self) -> None:
        ids = ["a", "b", "c", "d"]
        out = ensure_min_active_clients(["a"], ids, min_k=3, round_idx=2, base_seed=99)
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0], "a")
        self.assertTrue(set(out).issubset(set(ids)))

    def test_caps_at_cohort_size(self) -> None:
        ids = ["x", "y"]
        out = ensure_min_active_clients(["x"], ids, min_k=10, round_idx=1, base_seed=1)
        self.assertEqual(set(out), {"x", "y"})


class TestSampleActiveClients(unittest.TestCase):
    def test_reproducible_for_same_round_seed(self) -> None:
        ids = ["c1", "c2", "c3"]
        meta = {
            "c1": {"profile": PROFILE_ALWAYS_ON, "p_participate": 0.5},
            "c2": {"profile": PROFILE_ALWAYS_ON, "p_participate": 0.5},
            "c3": {"profile": PROFILE_ALWAYS_ON, "p_participate": 0.5},
        }
        a = sample_active_clients(3, ids, meta, base_seed=12345)
        b = sample_active_clients(3, ids, meta, base_seed=12345)
        self.assertEqual(a, b)

    def test_changes_when_round_changes(self) -> None:
        ids = ["c1", "c2", "c3", "c4"]
        meta = {cid: {"profile": PROFILE_ALWAYS_ON, "p_participate": 0.5} for cid in ids}
        a = set(sample_active_clients(1, ids, meta, 99))
        b = set(sample_active_clients(2, ids, meta, 99))
        # Extremely unlikely identical for two different rounds over 4 Bernoullis at 0.5
        self.assertNotEqual(a, b)

    def test_fallback_when_all_probabilities_zero(self) -> None:
        ids = ["x", "y"]
        meta = {
            "x": {"profile": PROFILE_MOBILE, "p_participate": 0.0},
            "y": {"profile": PROFILE_MOBILE, "p_participate": 0.0},
        }
        active = sample_active_clients(1, ids, meta, base_seed=1)
        self.assertEqual(set(active), set(ids))


if __name__ == "__main__":
    unittest.main()
