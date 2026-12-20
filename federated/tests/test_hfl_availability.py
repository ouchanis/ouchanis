"""Report naming + optional end-to-end HFL smoke (needs clean CSV + torch)."""

from __future__ import annotations

import unittest

from federated.orchestration.hfl_simulation import (
    _hfl_report_basename,
    _improvement_tag,
    _merge_shared_with_personal_head,
    _shared_state_dict_only,
    _summarize_per_client_test_metrics,
)
from federated.paths import CLEAN_CSV


class TestHflReportBasename(unittest.TestCase):
    def test_fedavg_no_availability(self) -> None:
        self.assertEqual(
            _hfl_report_basename("realistic", "fedavg", 0.0, "none", 42, 5, 1),
            "training_loop_realistic_seed42_r5",
        )

    def test_fedavg_iot_includes_seed_rounds_and_min(self) -> None:
        self.assertEqual(
            _hfl_report_basename("realistic", "fedavg", 0.0, "iot_realistic", 42, 20, 3),
            "training_loop_realistic_avail_iot_seed42_r20_k3",
        )
        self.assertEqual(
            _hfl_report_basename("realistic", "fedavg", 0.0, "iot_realistic", 7, 5, 1),
            "training_loop_realistic_avail_iot_seed7_r5_k1",
        )

    def test_fedprox_full_participation_includes_seed_rounds(self) -> None:
        self.assertEqual(
            _hfl_report_basename("realistic", "fedprox", 0.01, "none", 42, 50, 1),
            "training_loop_realistic_fedprox_mu0p01_seed42_r50",
        )

    def test_fedprox_iot(self) -> None:
        self.assertEqual(
            _hfl_report_basename("realistic", "fedprox", 0.01, "iot_realistic", 0, 30, 4),
            "training_loop_realistic_fedprox_mu0p01_avail_iot_seed0_r30_k4",
        )

    def test_lm_lstm_suffix(self) -> None:
        self.assertEqual(
            _hfl_report_basename("realistic", "fedavg", 0.0, "none", 42, 50, 1, "lstm"),
            "training_loop_realistic_lm_lstm_seed42_r50",
        )

    def test_extra_tag_sits_before_seed_suffix(self) -> None:
        self.assertEqual(
            _hfl_report_basename(
                "realistic",
                "fedavg",
                0.0,
                "none",
                42,
                5,
                1,
                "gru",
                "_ph_pwc0p25-4",
            ),
            "training_loop_realistic_lm_gru_ph_pwc0p25-4_seed42_r5",
        )

    def test_personalized_sequence_head_helpers(self) -> None:
        personal = {
            "lstm.weight_ih_l0": "old_shared",
            "fc.weight": "private_w",
            "fc.bias": "private_b",
        }
        shared = {"lstm.weight_ih_l0": "new_shared"}
        self.assertEqual(
            _shared_state_dict_only(personal, "lstm"),
            {"lstm.weight_ih_l0": "old_shared"},
        )
        self.assertEqual(
            _merge_shared_with_personal_head(shared, personal, "lstm"),
            {
                "lstm.weight_ih_l0": "new_shared",
                "fc.weight": "private_w",
                "fc.bias": "private_b",
            },
        )

    def test_clustered_improvement_tag(self) -> None:
        self.assertEqual(
            _improvement_tag(
                local_model="lstm",
                personalize_head=True,
                pos_weight_cap=(0.25, 4.0),
                cluster_strategy="profile",
            ),
            "_ph_pwc0p25-4_clprofile",
        )

    def test_per_client_metric_summary(self) -> None:
        summary = _summarize_per_client_test_metrics(
            [
                {"n_test_samples": 10, "test_accuracy": 0.8, "test_f1": 0.6},
                {"n_test_samples": 30, "test_accuracy": 1.0, "test_f1": 0.9},
            ]
        )
        self.assertAlmostEqual(summary["macro_test_f1"], 0.75)
        self.assertAlmostEqual(summary["weighted_test_f1"], 0.825)


@unittest.skipUnless(
    CLEAN_CSV.is_file(),
    f"dataset missing: {CLEAN_CSV} (integration tests skipped)",
)
class TestHflTrainingAvailabilityIntegration(unittest.TestCase):
    """One round, one client — tens of seconds on CPU; minutes acceptable on Kaggle."""

    def setUp(self) -> None:
        # Write reports to a temporary folder. The tracked files under
        # federated/reports/ have the same names and must not be overwritten
        # by a test run.
        import os
        import tempfile
        from pathlib import Path
        from unittest import mock

        import federated.orchestration.hfl_simulation as hfl

        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        patcher = mock.patch.object(hfl, "REPORTS_FL", Path(self._tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("FL_REPORT_TAG", None)

    def _minimal_kwargs(self) -> dict:
        return dict(
            mode="controlled",
            max_clients=1,
            rounds=1,
            local_epochs=1,
            batch_size=64,
            device="cpu",
            min_flows=300,
            seed=0,
        )

    def test_iot_realistic_runs_and_tags_summary(self) -> None:
        from federated.orchestration.hfl_simulation import run_training_loop

        out = run_training_loop(
            availability_profile="iot_realistic",
            min_active_clients=1,
            **self._minimal_kwargs(),
        )
        summary = out["summary"]
        self.assertEqual(summary["availability_profile"], "iot_realistic")
        self.assertIsNotNone(summary.get("iot_client_metadata"))
        self.assertIn("mean_expected_participation_rate", summary)
        self.assertTrue(
            out["report_path"].endswith("training_loop_controlled_avail_iot_seed0_r1_k1.json")
        )

    def test_none_profile_full_participation_logs(self) -> None:
        from federated.orchestration.hfl_simulation import run_training_loop

        out = run_training_loop(
            availability_profile="none",
            **self._minimal_kwargs(),
        )
        summary = out["summary"]
        self.assertEqual(summary["availability_profile"], "none")
        self.assertIsNone(summary.get("iot_client_metadata"))
        rl = summary["round_logs"][0]
        self.assertEqual(rl["n_active_clients"], rl["n_clients"])
        self.assertTrue(
            out["report_path"].endswith("training_loop_controlled_seed0_r1.json")
        )


if __name__ == "__main__":
    unittest.main()
