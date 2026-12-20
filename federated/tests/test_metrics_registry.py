"""Locks in the comprehensive counts-derived metric registry.

Every metric here is computed from a (TP, TN, FP, FN) quadruple alone,
so the test cases assert known closed-form values for a few
hand-checkable scenarios. If a future change accidentally drops a
metric or breaks one of the formulas, this test catches it before any
report regenerates with silently missing columns.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from federated.drl_gateway.evaluate import (
    COUNTS_METRIC_KEYS,
    classification_metrics_from_counts,
    per_client_metrics_from_counts,
)


class TestCountsMetricKeys(unittest.TestCase):
    def test_every_metric_key_is_present_for_a_balanced_count(self) -> None:
        # 90 TP / 90 TN / 10 FP / 10 FN — non-degenerate so every metric
        # is finite, including DOR / LR+ / LR-.
        m = classification_metrics_from_counts({"TP": 90, "TN": 90, "FP": 10, "FN": 10})
        for key in COUNTS_METRIC_KEYS:
            self.assertIn(key, m, msg=f"missing key in registry: {key}")
            self.assertTrue(
                np.isfinite(float(m[key])),
                msg=f"{key} should be finite for a non-degenerate count: got {m[key]}",
            )

    def test_known_closed_form_values(self) -> None:
        # TP=80, TN=85, FP=15, FN=20 -> N=200, prevalence=0.5
        m = classification_metrics_from_counts({"TP": 80, "TN": 85, "FP": 15, "FN": 20})
        self.assertAlmostEqual(m["accuracy"], 165.0 / 200.0, places=10)
        self.assertAlmostEqual(m["error_rate"], 35.0 / 200.0, places=10)
        self.assertAlmostEqual(m["precision"], 80.0 / 95.0, places=10)
        self.assertAlmostEqual(m["recall"], 80.0 / 100.0, places=10)
        self.assertAlmostEqual(m["specificity"], 85.0 / 100.0, places=10)
        self.assertAlmostEqual(m["npv"], 85.0 / 105.0, places=10)
        self.assertAlmostEqual(m["fpr"], 15.0 / 100.0, places=10)
        self.assertAlmostEqual(m["fnr"], 20.0 / 100.0, places=10)
        self.assertAlmostEqual(m["prevalence"], 0.5, places=10)
        self.assertAlmostEqual(m["detection_rate"], 80.0 / 200.0, places=10)
        self.assertAlmostEqual(m["false_alarm_rate"], 15.0 / 200.0, places=10)
        self.assertAlmostEqual(m["detection_prevalence"], 95.0 / 200.0, places=10)

        # F-beta closed forms
        p, r = 80.0 / 95.0, 0.8
        self.assertAlmostEqual(m["f1"], 2 * p * r / (p + r), places=10)
        self.assertAlmostEqual(m["f2"], (1 + 4) * p * r / (4 * p + r), places=10)
        self.assertAlmostEqual(m["f0_5"], (1 + 0.25) * p * r / (0.25 * p + r), places=10)

        # Threat score / G-mean / Fowlkes-Mallows / Informedness
        self.assertAlmostEqual(m["threat_score"], 80.0 / (80.0 + 15.0 + 20.0), places=10)
        self.assertAlmostEqual(m["g_mean"], math.sqrt(0.8 * 0.85), places=10)
        self.assertAlmostEqual(m["fowlkes_mallows"], math.sqrt(p * 0.8), places=10)
        self.assertAlmostEqual(m["informedness"], 0.8 + 0.85 - 1.0, places=10)
        self.assertAlmostEqual(m["markedness"], p + 85.0 / 105.0 - 1.0, places=10)

        # MCC / Cohen's kappa closed forms
        denom = math.sqrt(95.0 * 100.0 * 100.0 * 105.0)
        self.assertAlmostEqual(m["mcc"], (80 * 85 - 15 * 20) / denom, places=10)
        p_o = 165.0 / 200.0
        p_e = (95.0 * 100.0 + 105.0 * 100.0) / (200.0 * 200.0)
        self.assertAlmostEqual(m["cohen_kappa"], (p_o - p_e) / (1.0 - p_e), places=10)

        # Diagnostic odds ratio / likelihood ratios
        self.assertAlmostEqual(m["diagnostic_odds_ratio"], (80 * 85) / (15.0 * 20.0), places=10)
        self.assertAlmostEqual(m["likelihood_ratio_pos"], 0.8 / 0.15, places=10)
        self.assertAlmostEqual(m["likelihood_ratio_neg"], 0.2 / 0.85, places=10)

    def test_degenerate_single_class_client_does_not_crash(self) -> None:
        # Benign-only client: TP=0, FN=0, FP=5, TN=100. recall is
        # mathematically undefined (no actual positives) -> NaN.
        # Precision is well-defined at 0/5 = 0. Specificity is
        # well-defined. The function must not raise.
        m = classification_metrics_from_counts({"TP": 0, "TN": 100, "FP": 5, "FN": 0})
        self.assertTrue(np.isnan(m["recall"]))
        self.assertEqual(m["precision"], 0.0)
        self.assertAlmostEqual(m["specificity"], 100.0 / 105.0, places=10)
        # F1 needs (precision + recall) > 0; with recall=NaN it's NaN.
        self.assertTrue(np.isnan(m["f1"]))
        self.assertTrue(np.isnan(m["f2"]))
        # Prevalence is 0 (no actual positives).
        self.assertEqual(m["prevalence"], 0.0)
        # Detection rate / detection prevalence are defined: TP/N and (TP+FP)/N.
        self.assertEqual(m["detection_rate"], 0.0)
        self.assertAlmostEqual(m["detection_prevalence"], 5.0 / 105.0, places=10)

    def test_perfect_classification_caps_likelihood_and_dor(self) -> None:
        # 100 TP / 100 TN / 0 FP / 0 FN — DOR is undefined (divide by 0
        # in either factor), LR+ is undefined (specificity == 1 -> fpr
        # == 0), LR- is finite at 0/1 = 0.
        m = classification_metrics_from_counts({"TP": 100, "TN": 100, "FP": 0, "FN": 0})
        self.assertAlmostEqual(m["accuracy"], 1.0, places=10)
        self.assertAlmostEqual(m["mcc"], 1.0, places=10)
        self.assertAlmostEqual(m["cohen_kappa"], 1.0, places=10)
        self.assertTrue(np.isnan(m["diagnostic_odds_ratio"]))
        self.assertTrue(np.isnan(m["likelihood_ratio_pos"]))
        self.assertEqual(float(m["likelihood_ratio_neg"]), 0.0)


class TestPerClientMetricsBuilder(unittest.TestCase):
    def test_per_client_writer_emits_all_test_keys_and_carries_extras(self) -> None:
        row = per_client_metrics_from_counts(
            client_id="device_X",
            counts={"TP": 80, "TN": 85, "FP": 15, "FN": 20},
            n_test_samples=200,
            extras={
                "observe_action_rate": 0.6,
                "mean_episode_reward": 12.34,
                "client_profile": "mixed",
            },
        )
        self.assertEqual(row["client_id"], "device_X")
        self.assertEqual(row["n_test_samples"], 200)
        self.assertEqual(row["tp"], 80)
        self.assertEqual(row["tn"], 85)
        self.assertEqual(row["fp"], 15)
        self.assertEqual(row["fn"], 20)
        self.assertEqual(row["test_pos_count"], 100)
        self.assertEqual(row["pred_pos_count"], 95)
        # Every key the registry promises must be present and finite.
        for key in COUNTS_METRIC_KEYS:
            self.assertIn(f"test_{key}", row, msg=f"missing test_{key} in per-client row")
            self.assertTrue(
                np.isfinite(float(row[f"test_{key}"])),
                msg=f"test_{key} should be finite, got {row[f'test_{key}']}",
            )
        # Extras passthrough
        self.assertAlmostEqual(row["observe_action_rate"], 0.6)
        self.assertAlmostEqual(row["mean_episode_reward"], 12.34)
        self.assertEqual(row["client_profile"], "mixed")

    def test_per_client_writer_coerces_nan_to_zero(self) -> None:
        # Single-class (benign-only) client: precision / recall / f1 are
        # mathematically undefined -> NaN in the registry, but the per-
        # client writer coerces to 0.0 so JSON serialization stays clean
        # and macro / weighted aggregators don't drop the row entirely.
        row = per_client_metrics_from_counts(
            client_id="benign_only",
            counts={"TP": 0, "TN": 100, "FP": 5, "FN": 0},
            n_test_samples=105,
        )
        self.assertEqual(row["test_recall"], 0.0)
        self.assertEqual(row["test_precision"], 0.0)
        self.assertEqual(row["test_f1"], 0.0)
        # Specificity is well-defined here, must not get coerced.
        self.assertAlmostEqual(row["test_specificity"], 100.0 / 105.0, places=10)


class TestAggregateRegistry(unittest.TestCase):
    """Confirm the baseline ``aggregate_per_client_metrics`` picks up every
    metric the registry produces and emits macro / weighted / micro
    versions.
    """

    def test_aggregator_emits_all_three_aggregations_for_every_key(self) -> None:
        from federated.scripts.baselines._common import aggregate_per_client_metrics

        rows = [
            per_client_metrics_from_counts(
                client_id="a",
                counts={"TP": 80, "TN": 85, "FP": 15, "FN": 20},
                n_test_samples=200,
            ),
            per_client_metrics_from_counts(
                client_id="b",
                counts={"TP": 50, "TN": 40, "FP": 10, "FN": 5},
                n_test_samples=105,
            ),
        ]
        out = aggregate_per_client_metrics(rows)
        for key in COUNTS_METRIC_KEYS:
            self.assertIn(f"macro_test_{key}", out, msg=f"macro_test_{key} missing")
            self.assertIn(f"weighted_test_{key}", out, msg=f"weighted_test_{key} missing")
            # micro_ should be present for every counts-derived metric
            # except the rare ones that go NaN on the pooled count.
            # For this test we picked safe non-degenerate counts, so all
            # micro_ values must also be finite & present.
            self.assertIn(f"micro_test_{key}", out, msg=f"micro_test_{key} missing")
            self.assertTrue(
                np.isfinite(float(out[f"micro_test_{key}"])),
                msg=f"micro_test_{key} should be finite",
            )
        # Confusion totals
        self.assertEqual(out["total_tp"], 130)
        self.assertEqual(out["total_tn"], 125)
        self.assertEqual(out["total_fp"], 25)
        self.assertEqual(out["total_fn"], 25)


if __name__ == "__main__":
    unittest.main()
