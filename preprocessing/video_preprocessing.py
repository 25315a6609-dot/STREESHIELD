import os

import cv2
import numpy as np


FRAME_INTERVAL = 20
SEQUENCE_LENGTH = 16
IMAGE_SIZE = (128, 128)
MAX_VIDEO_FRAMES_TO_SCAN = 18000

FACE_DETECTION_OPTIONS = {
    "scaleFactor": 1.05,
    "minNeighbors": 3,
    "minSize": (20, 20),
}


def require_class_directories(root_path, classes):
    for class_name in classes:
        class_path = os.path.join(root_path, class_name)
        if not os.path.isdir(class_path):
            raise FileNotFoundError(
                f"Missing input class directory: {class_path}"
            )


def ensure_empty_output_directory(output_path, operation):
    if os.path.lexists(output_path):
        if not os.path.isdir(output_path) or os.listdir(output_path):
            raise FileExistsError(
                f"Refusing to overwrite existing {operation} output: "
                f"{output_path}. Choose a new or empty output directory."
            )


def extract_largest_face(frame, detector):
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected a color BGR video frame.")

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = detector.detectMultiScale(
        gray,
        **FACE_DETECTION_OPTIONS,
    )

    if len(faces) == 0:
        return None

    x, y, width, height = (
        int(value)
        for value in max(faces, key=lambda face: int(face[2]) * int(face[3]))
    )
    face = frame[y:y + height, x:x + width]
    if face.size == 0:
        return None

    return cv2.resize(face, IMAGE_SIZE)


def normalize_bgr_face(face):
    if face is None or face.ndim != 3 or face.shape[2] != 3:
        raise ValueError("Expected a color BGR face image.")

    face = cv2.resize(face, IMAGE_SIZE)
    face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    return face.astype(np.float32) / 255.0
