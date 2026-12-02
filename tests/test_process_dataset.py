import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from preprocessing.process_dataset import process_dataset


class EmptyFaceDetector:
    def detectMultiScale(self, image, **kwargs):
        return ()


class StaticFaceDetector:
    def detectMultiScale(self, image, **kwargs):
        return [(5, 5, 20, 20)]


class ProcessDatasetTests(unittest.TestCase):
    def test_persists_processed_no_face_and_failed_image_outcomes(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_root = root / "raw"
            output_root = root / "new_processed"
            report_path = output_root / "preprocessing_outcomes.jsonl"

            for split in ("train", "valid"):
                for class_name in ("real", "fake"):
                    (source_root / split / class_name).mkdir(parents=True)

            image = np.zeros((64, 64, 3), dtype=np.uint8)
            cv2.imwrite(
                str(source_root / "train" / "real" / "no_face.jpg"),
                image,
            )
            (source_root / "train" / "real" / "corrupt.jpg").write_bytes(
                b"not an image"
            )

            summary = process_dataset(
                source_root,
                output_root,
                report_path,
                face_detector=EmptyFaceDetector(),
            )

            records = [
                json.loads(line)
                for line in report_path.read_text(encoding="utf-8").splitlines()
            ]
            outcomes = {
                record["source_path"]: record
                for record in records
                if record["record_type"] == "image_outcome"
            }
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["no_face"], 1)
            self.assertEqual(summary["failed"], 1)
            self.assertEqual(outcomes["train/real/no_face.jpg"]["status"], "no_face")
            self.assertEqual(outcomes["train/real/corrupt.jpg"]["status"], "failed")
            self.assertIsNotNone(outcomes["train/real/corrupt.jpg"]["error"])
            self.assertEqual(records[-1]["record_type"], "run_completed")

    def test_persists_successful_processing_and_output_path(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_root = root / "raw"
            output_root = root / "new_processed"
            report_path = output_root / "preprocessing_outcomes.jsonl"
            for class_name in ("real", "fake"):
                (source_root / "train" / class_name).mkdir(parents=True)

            source_image = source_root / "train" / "real" / "face.png"
            cv2.imwrite(
                str(source_image),
                np.full((64, 64, 3), 127, dtype=np.uint8),
            )

            summary = process_dataset(
                source_root,
                output_root,
                report_path,
                splits=("train",),
                face_detector=StaticFaceDetector(),
            )

            record = json.loads(report_path.read_text(encoding="utf-8").splitlines()[1])
            output_image = output_root / record["output_path"]
            self.assertEqual(summary["processed"], 1)
            self.assertEqual(record["status"], "processed")
            self.assertTrue(output_image.is_file())
            self.assertEqual(cv2.imread(str(output_image)).shape[:2], (128, 128))

    def test_refuses_to_overwrite_an_existing_dataset_copy(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source_root = root / "raw"
            output_root = root / "existing_output"
            report_path = root / "outcomes.jsonl"
            source_root.mkdir()
            output_root.mkdir()

            with self.assertRaisesRegex(FileExistsError, "overwrite"):
                process_dataset(
                    source_root,
                    output_root,
                    report_path,
                    face_detector=EmptyFaceDetector(),
                )


if __name__ == "__main__":
    unittest.main()
