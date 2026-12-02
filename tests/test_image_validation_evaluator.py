import json
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import tensorflow as tf


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.evaluate_image_validation import evaluate_validation


class ImageValidationEvaluatorTests(unittest.TestCase):
    def test_evaluator_uses_only_validation_and_records_provenance(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_root = os.path.join(temp_dir, "dataset")
            for class_name in ("real", "fake"):
                class_path = os.path.join(
                    dataset_root,
                    "valid",
                    class_name,
                )
                os.makedirs(class_path)
                for index in range(2):
                    image = np.full(
                        (16, 16, 3),
                        20 + index,
                        dtype=np.uint8,
                    )
                    self.assertTrue(
                        cv2.imwrite(
                            os.path.join(class_path, f"{index}.jpg"),
                            image,
                        )
                    )

            os.makedirs(os.path.join(dataset_root, "test", "real"))
            with open(
                os.path.join(dataset_root, "dataset_manifest.json"),
                "w",
                encoding="utf-8",
            ) as manifest_file:
                json.dump({"test_membership": ["test/real/held.jpg"]}, manifest_file)

            model_path = os.path.join(temp_dir, "model.keras")
            model = tf.keras.Sequential(
                [
                    tf.keras.layers.Input(shape=(128, 128, 3)),
                    tf.keras.layers.GlobalAveragePooling2D(),
                    tf.keras.layers.Dense(1, activation="sigmoid"),
                ]
            )
            model.save(model_path)

            result = evaluate_validation(model_path, dataset_root)

        self.assertEqual(result["sample_count"], 4)
        self.assertEqual(result["class_counts"], {"real": 2, "fake": 2})
        self.assertEqual(
            result["evaluation_status"],
            "validation_only_used_for_checkpoint_selection_not_independent",
        )
        self.assertEqual(result["metrics"]["sample_count"], 4)
        self.assertIn("brier_score", result["metrics"])
        self.assertIn("expected_calibration_error", result["metrics"])
        json.dumps(result)

    def test_refuses_to_overwrite_validation_report_even_with_env_override(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "existing.json")
            with open(output_path, "w", encoding="utf-8") as file:
                file.write("{}")

            with patch(
                "evaluation.evaluate_image_validation.OUTPUT_PATH",
                output_path,
            ):
                with patch.dict(
                    os.environ,
                    {"STREESHIELD_IMAGE_VALIDATION_METRICS": output_path},
                ):
                    with self.assertRaisesRegex(
                        FileExistsError,
                        "Refusing to overwrite",
                    ):
                        from evaluation.evaluate_image_validation import main
                        main()


if __name__ == "__main__":
    unittest.main()
