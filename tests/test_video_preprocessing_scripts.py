import os
import tempfile
import unittest
from unittest import mock

import numpy as np

from preprocessing import create_sequences, extract_frames, process_video_frames


class FakeCapture:
    def __init__(self, frame):
        self.frame = frame
        self.read_count = 0
        self.released = False

    def isOpened(self):
        return True

    def read(self):
        self.read_count += 1
        if self.read_count == 1:
            return True, self.frame
        return False, None

    def release(self):
        self.released = True


class VideoPreprocessingScriptTests(unittest.TestCase):
    def _create_class_directories(self, root):
        for class_name in ("real", "fake"):
            os.makedirs(os.path.join(root, class_name))

    def test_extract_frames_uses_new_output_and_releases_capture(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = os.path.join(temp_dir, "original")
            output_path = os.path.join(temp_dir, "frames")
            self._create_class_directories(input_path)
            video_path = os.path.join(input_path, "real", "sample.mp4")
            with open(video_path, "wb") as file:
                file.write(b"video placeholder")

            capture = FakeCapture(np.zeros((8, 8, 3), dtype=np.uint8))
            with (
                mock.patch.object(
                    extract_frames.cv2,
                    "VideoCapture",
                    return_value=capture,
                ),
                mock.patch.object(extract_frames.cv2, "imwrite", return_value=True),
            ):
                summary = extract_frames.extract_frames(
                    input_path,
                    output_path,
                    frame_interval=1,
                )

        self.assertEqual(summary["videos_processed"], 1)
        self.assertEqual(summary["frames_saved"], 1)
        self.assertTrue(capture.released)

    def test_frame_processing_refuses_nonempty_output_without_deleting_it(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = os.path.join(temp_dir, "frames")
            output_path = os.path.join(temp_dir, "processed")
            self._create_class_directories(input_path)
            os.makedirs(output_path)
            marker = os.path.join(output_path, "keep.txt")
            with open(marker, "w", encoding="utf-8") as file:
                file.write("preserve")

            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                process_video_frames.process_video_frames(
                    input_path,
                    output_path,
                    face_detector=object(),
                )

            self.assertTrue(os.path.isfile(marker))

    def test_sequence_creation_refuses_nonempty_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = os.path.join(temp_dir, "processed")
            output_path = os.path.join(temp_dir, "sequences")
            self._create_class_directories(input_path)
            os.makedirs(output_path)
            marker = os.path.join(output_path, "existing.npy")
            with open(marker, "wb") as file:
                file.write(b"preserve")

            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                create_sequences.create_sequences(input_path, output_path)

            self.assertTrue(os.path.isfile(marker))

    def test_sequence_creation_writes_only_current_run_sequences(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = os.path.join(temp_dir, "processed")
            output_path = os.path.join(temp_dir, "sequences")
            self._create_class_directories(input_path)
            video_path = os.path.join(input_path, "real", "sample")
            os.makedirs(video_path)
            for frame_index in range(2):
                frame_path = os.path.join(video_path, f"frame_{frame_index}.jpg")
                with open(frame_path, "wb") as file:
                    file.write(b"frame placeholder")

            with (
                mock.patch.object(create_sequences, "SEQUENCE_LENGTH", 2),
                mock.patch.object(
                    create_sequences.cv2,
                    "imread",
                    return_value=np.full(
                        (128, 128, 3),
                        255,
                        dtype=np.uint8,
                    ),
                ),
            ):
                summary = create_sequences.create_sequences(
                    input_path,
                    output_path,
                )

            output_file = os.path.join(
                output_path,
                "real",
                "sample",
                "sample_sequence_000.npy",
            )
            sequence = np.load(output_file, allow_pickle=False)

        self.assertEqual(summary["sequences_created"], 1)
        self.assertEqual(sequence.shape, (2, 128, 128, 3))
        self.assertTrue(np.all(sequence == 1.0))

    def test_frame_processing_saves_detected_faces(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = os.path.join(temp_dir, "frames")
            output_path = os.path.join(temp_dir, "processed")
            self._create_class_directories(input_path)
            video_path = os.path.join(input_path, "fake", "sample")
            os.makedirs(video_path)
            with open(os.path.join(video_path, "frame.jpg"), "wb") as file:
                file.write(b"frame placeholder")

            face = np.zeros((128, 128, 3), dtype=np.uint8)
            with (
                mock.patch.object(
                    process_video_frames.cv2,
                    "imread",
                    return_value=np.zeros((8, 8, 3), dtype=np.uint8),
                ),
                mock.patch.object(
                    process_video_frames,
                    "extract_largest_face",
                    return_value=face,
                ),
                mock.patch.object(
                    process_video_frames.cv2,
                    "imwrite",
                    return_value=True,
                ),
            ):
                summary = process_video_frames.process_video_frames(
                    input_path,
                    output_path,
                    face_detector=object(),
                )

        self.assertEqual(summary["frames_tested"], 1)
        self.assertEqual(summary["faces_processed"], 1)


if __name__ == "__main__":
    unittest.main()
