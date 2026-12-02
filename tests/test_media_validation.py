import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_PREPROCESSING_DIR = os.path.join(
    PROJECT_ROOT,
    "app",
    "preprocessing",
)

if APP_PREPROCESSING_DIR not in sys.path:
    sys.path.insert(0, APP_PREPROCESSING_DIR)

from media_validation import (
    ALLOWED_IMAGE_SUFFIXES,
    ALLOWED_VIDEO_SUFFIXES,
    MAX_IMAGE_UPLOAD_BYTES,
    MAX_VIDEO_UPLOAD_BYTES,
    preprocess_image,
    temporary_uploaded_video,
    validate_upload_extension,
    validate_upload_size,
)
from video_processor import process_video


class MockUpload:
    def __init__(self, name, content=b"test"):
        self.name = name
        self.size = len(content)
        self._content = content

    def getbuffer(self):
        return memoryview(self._content)


class MediaValidationTests(unittest.TestCase):

    def test_valid_image_extensions_are_accepted(self):
        upload = MockUpload("face.JPEG", b"image")

        validate_upload_size(
            upload,
            MAX_IMAGE_UPLOAD_BYTES,
            "Image",
        )
        suffix = validate_upload_extension(
            upload,
            ALLOWED_IMAGE_SUFFIXES,
            "Image",
        )

        self.assertEqual(suffix, ".jpeg")

    def test_invalid_extension_empty_and_oversized_uploads_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported image format"):
            validate_upload_extension(
                MockUpload("face.txt"),
                ALLOWED_IMAGE_SUFFIXES,
                "Image",
            )

        with self.assertRaisesRegex(ValueError, "empty"):
            validate_upload_size(
                MockUpload("face.jpg", b""),
                MAX_IMAGE_UPLOAD_BYTES,
                "Image",
            )

        with self.assertRaisesRegex(ValueError, "too large"):
            validate_upload_size(
                MockUpload("face.jpg", b"x" * (MAX_IMAGE_UPLOAD_BYTES + 1)),
                MAX_IMAGE_UPLOAD_BYTES,
                "Image",
            )

    def test_corrupted_image_content_is_rejected_by_decoder(self):
        corrupt = np.frombuffer(b"not-an-image", dtype=np.uint8)
        image = cv2.imdecode(corrupt, cv2.IMREAD_COLOR)

        self.assertIsNone(image)

    def test_temporary_video_is_unique_and_removed_after_exception(self):
        upload = MockUpload("clip.mp4", b"video")
        created_paths = []

        for _ in range(2):
            with temporary_uploaded_video(upload) as path:
                created_paths.append(path)
                self.assertTrue(os.path.isfile(path))

        self.assertEqual(len(set(created_paths)), 2)

        for path in created_paths:
            self.assertFalse(os.path.exists(path))

        upload = MockUpload("clip.mp4", b"video")

        with self.assertRaisesRegex(RuntimeError, "simulated processing failure"):
            with temporary_uploaded_video(upload) as path:
                self.assertTrue(os.path.isfile(path))
                created_on_failure = path
                raise RuntimeError("simulated processing failure")

        self.assertFalse(os.path.exists(created_on_failure))

    def test_invalid_video_extension_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported video"):
            validate_upload_extension(
                MockUpload("clip.exe"),
                ALLOWED_VIDEO_SUFFIXES,
                "Video",
            )


class ImagePreprocessingTests(unittest.TestCase):

    @staticmethod
    def encode_jpeg(image):
        success, encoded = cv2.imencode(
            ".jpg",
            image,
        )
        if not success:
            raise RuntimeError("Could not create test JPEG.")
        return encoded.tobytes()

    def test_original_images_of_different_sizes_follow_same_pipeline(self):
        for size in [(64, 64), (256, 192), (128, 128)]:
            with self.subTest(size=size):
                image = np.zeros(
                    (size[1], size[0], 3),
                    dtype=np.uint8,
                )
                image[:, :, 2] = 255

                detector = MagicMock()
                detector.detectMultiScale.return_value = (
                    np.array([0, 0, size[0], size[1]], dtype=np.int32),
                )

                tensor, display_face = preprocess_image(
                    self.encode_jpeg(image),
                    detector,
                )

                self.assertIsNotNone(tensor)
                self.assertEqual(tensor.shape, (1, 128, 128, 3))
                self.assertEqual(display_face.shape, (128, 128, 3))
                self.assertGreaterEqual(float(display_face.min()), 0.0)
                self.assertLessEqual(float(display_face.max()), 1.0)

                detector.detectMultiScale.assert_called_once()
                call = detector.detectMultiScale.call_args
                self.assertEqual(call.kwargs["scaleFactor"], 1.1)
                self.assertEqual(call.kwargs["minNeighbors"], 5)
                self.assertEqual(call.kwargs["minSize"], (30, 30))

    def test_128_square_image_is_not_a_processing_shortcut(self):
        image = np.zeros((128, 128, 3), dtype=np.uint8)
        detector = MagicMock()
        detector.detectMultiScale.return_value = (
            np.array([10, 10, 80, 80], dtype=np.int32),
        )

        tensor, display_face = preprocess_image(
            self.encode_jpeg(image),
            detector,
        )

        self.assertIsNotNone(tensor)
        detector.detectMultiScale.assert_called_once()
        self.assertEqual(display_face.shape, (128, 128, 3))

    def test_no_detected_face_returns_no_prediction_input(self):
        image = np.zeros((192, 192, 3), dtype=np.uint8)
        detector = MagicMock()
        detector.detectMultiScale.return_value = ()

        tensor, display_face = preprocess_image(
            self.encode_jpeg(image),
            detector,
        )

        self.assertIsNone(tensor)
        self.assertIsNone(display_face)

    def test_multiple_faces_use_largest_detected_face(self):
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        image[:, :, 2] = 255

        detector = MagicMock()
        detector.detectMultiScale.return_value = (
            np.array([10, 20, 40, 50], dtype=np.int32),
            np.array([150, 30, 90, 100], dtype=np.int32),
        )

        tensor, display_face = preprocess_image(
            self.encode_jpeg(image),
            detector,
        )

        self.assertIsNotNone(tensor)
        self.assertEqual(tensor.shape, (1, 128, 128, 3))
        self.assertEqual(display_face.shape, (128, 128, 3))
        self.assertTrue(
            np.mean(display_face[:, :, 0]) > 0.95
        )

    def test_rgb_conversion_and_normalization_are_training_compatible(self):
        bgr_image = np.zeros((128, 128, 3), dtype=np.uint8)
        bgr_image[:, :, 2] = 255

        detector = MagicMock()
        detector.detectMultiScale.return_value = (
            np.array([0, 0, 128, 128], dtype=np.int32),
        )

        tensor, display_face = preprocess_image(
            self.encode_jpeg(bgr_image),
            detector,
        )

        self.assertEqual(tensor.dtype, np.float32)
        self.assertEqual(tensor.shape, (1, 128, 128, 3))
        self.assertTrue(
            np.allclose(display_face[:, :, 0], 1.0, atol=0.02)
        )
        self.assertTrue(
            np.allclose(display_face[:, :, 1], 0.0, atol=0.02)
        )
        self.assertTrue(
            np.allclose(display_face[:, :, 2], 0.0, atol=0.02)
        )

    def test_corrupted_image_raises_clear_failure(self):
        detector = MagicMock()

        with self.assertRaisesRegex(ValueError, "could not be read"):
            preprocess_image(
                b"not-an-image",
                detector,
            )

        detector.detectMultiScale.assert_not_called()


class FakeCapture:
    def __init__(self, frames, opened=True):
        self.frames = list(frames)
        self.opened = opened
        self.released = False

    def isOpened(self):
        return self.opened

    def get(self, prop):
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return len(self.frames)
        if prop == cv2.CAP_PROP_FPS:
            return 25.0
        return 0

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        self.released = True


class VideoProcessorTests(unittest.TestCase):

    @patch("video_processor.cv2.VideoCapture")
    def test_corrupted_video_is_rejected(self, video_capture):
        video_capture.return_value = FakeCapture([], opened=False)

        with tempfile.NamedTemporaryFile(suffix=".mp4") as video_file:
            with self.assertRaisesRegex(ValueError, "Could not open"):
                process_video(video_file.name, MagicMock())

    @patch("video_processor.cv2.VideoCapture")
    def test_no_detectable_faces_is_rejected(self, video_capture):
        frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(40)]
        video_capture.return_value = FakeCapture(frames)

        detector = MagicMock()
        detector.detectMultiScale.return_value = ()

        with tempfile.NamedTemporaryFile(suffix=".mp4") as video_file:
            with self.assertRaisesRegex(
                ValueError,
                "Not enough interval-20 face frames",
            ):
                process_video(video_file.name, detector)

    @patch("video_processor.cv2.VideoCapture")
    def test_insufficient_usable_faces_is_rejected(self, video_capture):
        frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(8)]
        video_capture.return_value = FakeCapture(frames)

        detector = MagicMock()
        detector.detectMultiScale.return_value = (np.array([10, 10, 20, 20]),)

        with tempfile.NamedTemporaryFile(suffix=".mp4") as video_file:
            with self.assertRaisesRegex(ValueError, "Usable face frames: 1"):
                process_video(video_file.name, detector)

    @patch("video_processor.cv2.VideoCapture")
    def test_video_uses_training_interval_and_shared_face_normalization(
        self,
        video_capture,
    ):
        frames = [
            np.full((64, 64, 3), index % 255, dtype=np.uint8)
            for index in range(301)
        ]
        capture = FakeCapture(frames)
        video_capture.return_value = capture

        detector = MagicMock()
        detector.detectMultiScale.return_value = (
            np.array([0, 0, 64, 64], dtype=np.int32),
        )

        with tempfile.NamedTemporaryFile(suffix=".mp4") as video_file:
            sequence, metadata = process_video(video_file.name, detector)

        self.assertEqual(sequence.shape, (16, 128, 128, 3))
        self.assertEqual(sequence.dtype, np.float32)
        self.assertTrue(np.isfinite(sequence).all())
        self.assertGreaterEqual(float(sequence.min()), 0.0)
        self.assertLessEqual(float(sequence.max()), 1.0)
        self.assertEqual(metadata["sampled_frames"], 16)
        self.assertEqual(metadata["usable_face_frames"], 16)
        self.assertEqual(detector.detectMultiScale.call_count, 16)
        self.assertTrue(capture.released)


if __name__ == "__main__":
    unittest.main()
