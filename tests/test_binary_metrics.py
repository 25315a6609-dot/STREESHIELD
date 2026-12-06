import unittest

import numpy as np

from evaluation.binary_metrics import calculate_binary_metrics
from evaluation.compare_model_metrics import calculate_metrics


class BinaryMetricsTests(unittest.TestCase):
    def test_collapsed_predictions_show_per_class_and_macro_performance(self):
        metrics = calculate_binary_metrics(
            y_true=[0, 0, 1, 1],
            y_predicted=[1, 1, 1, 1],
            y_scores=[0.1, 0.2, 0.3, 0.4],
        )

        self.assertEqual(metrics["confusion_matrix"], [[0, 2], [0, 2]])
        self.assertEqual(metrics["per_class"]["real"]["recall"], 0.0)
        self.assertEqual(metrics["per_class"]["fake"]["recall"], 1.0)
        self.assertAlmostEqual(
            metrics["macro_average"]["f1_score"],
            1 / 3,
        )
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertEqual(metrics["pr_auc"], 1.0)
        self.assertEqual(metrics["pr_auc_method"], "average_precision")

    def test_roc_auc_is_explicitly_undefined_for_single_class(self):
        metrics = calculate_binary_metrics(
            y_true=[1, 1],
            y_predicted=[1, 1],
            y_scores=[0.6, 0.7],
        )

        self.assertIsNone(metrics["roc_auc"])
        self.assertIn("only one class", metrics["roc_auc_status"])
        self.assertIsNone(metrics["pr_auc"])
        self.assertIn("only one class", metrics["pr_auc_status"])

    def test_pr_auc_uses_positive_class_ranking(self):
        metrics = calculate_binary_metrics(
            y_true=[0, 0, 1, 1],
            y_predicted=[0, 0, 1, 1],
            y_scores=[0.1, 0.4, 0.35, 0.8],
        )

        self.assertAlmostEqual(metrics["pr_auc"], 5 / 6)

    def test_rejects_mismatched_metric_inputs(self):
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            calculate_binary_metrics(
                y_true=[0],
                y_predicted=[0, 1],
                y_scores=[0.2],
            )

    def test_rejects_non_finite_scores(self):
        with self.assertRaisesRegex(ValueError, "finite values"):
            calculate_binary_metrics(
                y_true=[0, 1],
                y_predicted=[0, 1],
                y_scores=[0.2, np.nan],
            )

    def test_reports_brier_score_and_top_label_calibration(self):
        metrics = calculate_binary_metrics(
            y_true=[0, 1, 0, 1],
            y_predicted=[0, 1, 0, 1],
            y_scores=[0.1, 0.9, 0.2, 0.8],
        )

        self.assertAlmostEqual(metrics["brier_score"], 0.025)
        self.assertAlmostEqual(
            metrics["expected_calibration_error"],
            0.15,
        )
        self.assertEqual(
            sum(item["count"] for item in metrics["calibration_bins"]),
            4,
        )

    def test_legacy_consumer_preserves_metrics_and_reports_pr_auc(self):
        metrics = calculate_metrics(
            y_true=[0, 0, 1, 1],
            y_pred=[0, 0, 1, 1],
            y_score=[0.1, 0.4, 0.35, 0.8],
        )

        self.assertEqual(
            set(metrics).intersection(
                {"accuracy", "precision", "recall", "f1", "roc_auc"}
            ),
            {"accuracy", "precision", "recall", "f1", "roc_auc"},
        )
        self.assertAlmostEqual(metrics["pr_auc"], 5 / 6)

    def test_legacy_consumer_marks_auc_undefined_for_single_class(self):
        metrics = calculate_metrics(
            y_true=[1, 1],
            y_pred=[1, 1],
            y_score=[0.6, 0.7],
        )

        self.assertIsNone(metrics["roc_auc"])
        self.assertIsNone(metrics["pr_auc"])
        self.assertIn("only one class", metrics["pr_auc_status"])


if __name__ == "__main__":
    unittest.main()
