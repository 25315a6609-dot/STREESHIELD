import hashlib
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from training import train_3d_cnn


class ThreeDCnnTrainingSafetyTests(unittest.TestCase):
    def _create_split(self, root, sequence_values):
        split_path = os.path.join(root, "train")
        for class_name in ("real", "fake"):
            video_path = os.path.join(split_path, class_name, "video_1")
            os.makedirs(video_path)
            values = sequence_values.get(
                class_name,
                np.zeros((2, 2, 2, 3), dtype=np.float32),
            )
            np.save(os.path.join(video_path, "sequence.npy"), values)
        return root

    def test_module_import_exposes_training_entry_without_starting_training(self):
        self.assertTrue(callable(train_3d_cnn.main))

    def test_load_split_accepts_valid_sequences_from_both_classes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = self._create_split(temp_dir, {})
            with mock.patch.object(train_3d_cnn, "INPUT_SHAPE", (2, 2, 2, 3)):
                sequences, labels = train_3d_cnn.load_split(
                    "train",
                    dataset_path,
                )

        self.assertEqual(sequences.shape, (2, 2, 2, 2, 3))
        self.assertEqual(labels.tolist(), [0.0, 1.0])

    def test_load_split_rejects_non_finite_sequence_values(self):
        invalid_sequence = np.zeros((2, 2, 2, 3), dtype=np.float32)
        invalid_sequence[0, 0, 0, 0] = np.nan
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = self._create_split(
                temp_dir,
                {"fake": invalid_sequence},
            )
            with mock.patch.object(train_3d_cnn, "INPUT_SHAPE", (2, 2, 2, 3)):
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    train_3d_cnn.load_split("train", dataset_path)

    def test_load_split_rejects_out_of_range_values(self):
        invalid_sequence = np.full((2, 2, 2, 3), 1.5, dtype=np.float32)
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = self._create_split(
                temp_dir,
                {"fake": invalid_sequence},
            )
            with mock.patch.object(train_3d_cnn, "INPUT_SHAPE", (2, 2, 2, 3)):
                with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
                    train_3d_cnn.load_split("train", dataset_path)

    def test_dataset_hash_is_stable_and_tracks_model_input_content(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = self._create_split(temp_dir, {})
            fake_sequence_path = os.path.join(
                dataset_path,
                "train",
                "fake",
                "video_1",
                "sequence.npy",
            )
            digests = []
            with mock.patch.object(train_3d_cnn, "INPUT_SHAPE", (2, 2, 2, 3)):
                for _ in range(2):
                    hasher = hashlib.sha256()
                    train_3d_cnn.load_split(
                        "train",
                        dataset_path,
                        manifest_hasher=hasher,
                    )
                    digests.append(hasher.hexdigest())

                np.save(
                    fake_sequence_path,
                    np.full((2, 2, 2, 3), 0.5, dtype=np.float32),
                )
                changed_hasher = hashlib.sha256()
                train_3d_cnn.load_split(
                    "train",
                    dataset_path,
                    manifest_hasher=changed_hasher,
                )

        self.assertEqual(digests[0], digests[1])
        self.assertNotEqual(digests[0], changed_hasher.hexdigest())

    def test_training_refuses_existing_or_duplicate_output_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            existing_path = os.path.join(temp_dir, "existing.keras")
            with open(existing_path, "wb") as file:
                file.write(b"preserve")

            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                train_3d_cnn.validate_output_paths([existing_path])
            with open(existing_path, "rb") as file:
                self.assertEqual(file.read(), b"preserve")

            duplicate_path = os.path.join(temp_dir, "candidate.keras")
            with self.assertRaisesRegex(ValueError, "must be distinct"):
                train_3d_cnn.validate_output_paths(
                    [duplicate_path, duplicate_path]
                )


if __name__ == "__main__":
    unittest.main()
