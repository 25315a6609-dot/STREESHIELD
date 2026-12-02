import os
import tempfile
from contextlib import contextmanager

import cv2
import numpy as np


MAX_IMAGE_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_VIDEO_UPLOAD_BYTES = 250 * 1024 * 1024
ALLOWED_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
ALLOWED_VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_SIZE = (128, 128)


def preprocess_image(image_bytes, detector):
    """
    Decode and prepare one uploaded image for the Basic CNN.

    Every upload, regardless of its original dimensions, is decoded,
    searched for faces, and normalized using the same pipeline.
    """
    image_array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)

    if image is None:
        raise ValueError("The uploaded image could not be read.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )

    if len(faces) == 0:
        return None, None

    largest_face = max(
        faces,
        key=lambda face: int(face[2]) * int(face[3]),
    )
    x, y, w, h = (int(value) for value in largest_face)

    face = image[
        max(0, y):min(image.shape[0], y + h),
        max(0, x):min(image.shape[1], x + w),
    ]
    if face.size == 0:
        return None, None

    face = cv2.resize(face, IMAGE_SIZE)
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    face = face.astype(np.float32) / 255.0

    return np.expand_dims(face, axis=0), face


def validate_upload_size(uploaded_file, maximum_bytes, media_type):
    if not hasattr(uploaded_file, "size"):
        raise ValueError(f"{media_type} upload metadata is unavailable.")

    if uploaded_file.size <= 0:
        raise ValueError(f"{media_type} upload is empty.")

    if uploaded_file.size > maximum_bytes:
        maximum_mb = maximum_bytes / (1024 * 1024)
        raise ValueError(
            f"{media_type} is too large. "
            f"Maximum upload size is {maximum_mb:.0f} MB."
        )


def validate_upload_extension(
    uploaded_file,
    allowed_suffixes,
    media_type,
):
    name = getattr(uploaded_file, "name", "")
    suffix = os.path.splitext(str(name))[1].lower()

    if suffix not in allowed_suffixes:
        raise ValueError(f"Unsupported {media_type.lower()} format.")

    return suffix


@contextmanager
def temporary_uploaded_video(uploaded_video):
    validate_upload_size(
        uploaded_video,
        MAX_VIDEO_UPLOAD_BYTES,
        "Video",
    )
    suffix = validate_upload_extension(
        uploaded_video,
        ALLOWED_VIDEO_SUFFIXES,
        "Video",
    )

    temp_video_path = None

    try:
        with tempfile.NamedTemporaryFile(
            prefix="streesheild_",
            suffix=suffix,
            delete=False,
        ) as temp_video:
            temp_video_path = temp_video.name
            temp_video.write(uploaded_video.getbuffer())

        yield temp_video_path

    finally:
        if temp_video_path and os.path.exists(temp_video_path):
            os.remove(temp_video_path)
