import json
import os
import sys
import subprocess
import tempfile
import unittest

import pandas as pd


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANALYSIS_DIR = os.path.join(PROJECT_ROOT, "ai_analysis")
APP_DIR = os.path.join(PROJECT_ROOT, "app")

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

if ANALYSIS_DIR not in sys.path:
    sys.path.insert(0, ANALYSIS_DIR)

if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from ai_analyzer import STREESHIELDAnalyzer
from risk_assesment import STREESHIELDRiskAssessment
from model_assets import resolve_model_paths
from models.basic_cnn import build_basic_cnn


class CoreComponentTests(unittest.TestCase):

    def test_app_loads_trained_repository_model_artifacts(self):
        image_model, video_model = resolve_model_paths(PROJECT_ROOT)
        self.assertEqual(
            image_model,
            os.path.join(PROJECT_ROOT, "models", "trained_basic_cnn.keras"),
        )
        self.assertEqual(
            video_model,
            os.path.join(PROJECT_ROOT, "models", "trained_3d_cnn.keras"),
        )

    def test_image_training_help_does_not_start_training(self):
        script = os.path.join(PROJECT_ROOT, "training", "train_cnn.py")
        completed = subprocess.run(
            [sys.executable, script, "--help"],
            capture_output=True,
            text=True,
            timeout=30,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("Configure it", completed.stdout)
        self.assertNotIn("STARTING CNN TRAINING", completed.stdout)

    def test_image_training_refuses_existing_output_artifact(self):
        script = os.path.join(PROJECT_ROOT, "training", "train_cnn.py")
        env = os.environ.copy()
        env["STREESHIELD_IMAGE_OUTPUT_MODEL"] = os.path.join(
            PROJECT_ROOT,
            "models",
            "trained_basic_cnn.keras",
        )

        completed = subprocess.run(
            [sys.executable, script],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )

        self.assertNotEqual(completed.returncode, 0)
        self.assertIn(
            "Refusing to overwrite existing training output",
            completed.stderr,
        )
        self.assertNotIn("STARTING CNN TRAINING", completed.stdout)

    def test_basic_cnn_builder_matches_application_input_contract(self):
        model = build_basic_cnn()
        self.assertEqual(model.input_shape, (None, 128, 128, 3))
        self.assertEqual(model.output_shape, (None, 1))

    def test_split_script_refuses_existing_output_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source = os.path.join(temp_dir, "sequences")
            output = os.path.join(temp_dir, "split_sequences")

            os.makedirs(os.path.join(source, "real"))
            os.makedirs(os.path.join(source, "fake"))
            os.makedirs(output)

            marker = os.path.join(output, "preserve-me.txt")
            with open(marker, "w", encoding="utf-8") as file:
                file.write("original")

            script = os.path.join(
                PROJECT_ROOT,
                "preprocessing",
                "split_video_dataset.py",
            )

            env = os.environ.copy()
            env["STREESHIELD_VIDEO_SEQUENCE_DATASET"] = source
            env["STREESHIELD_VIDEO_SPLIT_OUTPUT"] = output

            completed = subprocess.run(
                [sys.executable, script],
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )

            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("Refusing to overwrite", completed.stderr)
            self.assertTrue(os.path.isfile(marker))

    def test_risk_assessment_is_rule_based_and_validated(self):
        assessment = STREESHIELDRiskAssessment()

        self.assertEqual(
            assessment.calculate_risk("FAKE", 87.42),
            "HIGH",
        )
        self.assertEqual(
            assessment.calculate_risk("REAL", 91.50),
            "LOW",
        )

        with self.assertRaises(ValueError):
            assessment.calculate_risk("UNKNOWN", 75.0)

        self.assertIn(
            "uncalibrated score",
            assessment.get_description("HIGH").lower(),
        )
        self.assertIn(
            "not a calibrated",
            assessment.get_description("HIGH").lower(),
        )

    def test_ai_analyzer_does_not_claim_detected_artifacts_as_facts(self):
        analyzer = STREESHIELDAnalyzer()
        result = analyzer.analyze_prediction(
            model_name="Basic CNN",
            prediction="FAKE",
            confidence=73.50,
            media_type="Image",
        )

        self.assertEqual(result["prediction"], "FAKE")
        self.assertIn("Uncalibrated model score", result["score_note"])
        self.assertIn(
            "uncalibrated top-class score",
            result["explanation"].lower(),
        )
        self.assertIn(
            "The model found patterns associated",
            " ".join(result["possible_indicators"]),
        )

    def test_historical_image_metrics_are_marked_non_independent(self):
        metrics_path = os.path.join(
            PROJECT_ROOT,
            "evaluation",
            "image_cnn_test_metrics.json",
        )
        with open(metrics_path, encoding="utf-8") as metrics_file:
            metrics = json.load(metrics_file)

        self.assertEqual(
            metrics["evaluation_status"],
            "exploratory_not_independent",
        )
        self.assertFalse(metrics["independent_test_valid"])

    def test_historical_image_prediction_rows_have_valid_schema(self):
        csv_path = os.path.join(
            PROJECT_ROOT,
            "evaluation",
            "test_predictions.csv",
        )
        data = pd.read_csv(csv_path)

        self.assertEqual(len(data), 398)
        self.assertEqual(set(data["actual_label"]), {"REAL", "FAKE"})
        self.assertTrue(
            data["predicted_label"].isin(["REAL", "FAKE"]).all()
        )
        self.assertTrue(
            data["predicted_probability"].between(0.0, 1.0).all()
        )


if __name__ == "__main__":
    unittest.main()
