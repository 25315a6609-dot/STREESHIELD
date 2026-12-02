import os
import sys

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)
PROJECT_PREPROCESSING_DIR = os.path.join(PROJECT_ROOT, "preprocessing")
if PROJECT_PREPROCESSING_DIR not in sys.path:
    sys.path.insert(0, PROJECT_PREPROCESSING_DIR)

from video_preprocessing import (
    FRAME_INTERVAL,
    IMAGE_SIZE,
    MAX_VIDEO_FRAMES_TO_SCAN,
    SEQUENCE_LENGTH,
    extract_largest_face,
    normalize_bgr_face,
)

# ==================================================
# LOAD FACE DETECTOR
# ==================================================

def load_face_detector():

    cascade_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    detector = cv2.CascadeClassifier(
        cascade_path
    )

    if detector.empty():
        raise RuntimeError(
            "Could not load Haar Cascade."
        )

    return detector


# ==================================================
# PROCESS VIDEO
# ==================================================

def process_video(
    video_path,
    face_detector
):

    if not os.path.exists(video_path):

        raise FileNotFoundError(
            f"Video not found:\n{video_path}"
        )


    capture = cv2.VideoCapture(
        video_path
    )

    if not capture.isOpened():

        raise ValueError(
            "Could not open uploaded video."
        )

    total_frames = int(
        capture.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    fps = capture.get(
        cv2.CAP_PROP_FPS
    )

    processed_faces = []
    sampled_frames = 0
    frame_number = 0

    try:
        while (
            frame_number < MAX_VIDEO_FRAMES_TO_SCAN
            and len(processed_faces) < SEQUENCE_LENGTH
        ):
            success, frame = capture.read()
            if not success:
                break

            if frame_number % FRAME_INTERVAL == 0:
                sampled_frames += 1
                face = extract_largest_face(frame, face_detector)
                if face is not None:
                    processed_faces.append(normalize_bgr_face(face))
            frame_number += 1

    finally:
        capture.release()

    if len(processed_faces) < SEQUENCE_LENGTH:
        limit_note = (
            f" within the first {MAX_VIDEO_FRAMES_TO_SCAN} video frames"
            if frame_number >= MAX_VIDEO_FRAMES_TO_SCAN
            else ""
        )
        raise ValueError(
            "Not enough interval-20 face frames for prediction"
            f"{limit_note}.\n"
            f"Total video frames: {total_frames}\n"
            f"Interval-20 sampled: {sampled_frames}\n"
            f"Usable face frames: {len(processed_faces)}\n"
            f"Required: {SEQUENCE_LENGTH}"
        )

    sequence = np.array(
        processed_faces,
        dtype=np.float32
    )

    expected_shape = (
        SEQUENCE_LENGTH,
        IMAGE_SIZE[0],
        IMAGE_SIZE[1],
        3
    )


    if sequence.shape != expected_shape:

        raise ValueError(
            f"Unexpected sequence shape: "
            f"{sequence.shape}"
        )

    metadata = {
        "total_video_frames":
            total_frames,
        "fps":
            fps,
        "sampled_frames":
            sampled_frames,
        "faces_detected":
            len(processed_faces),
        "usable_face_frames":
            len(processed_faces),
        "sequence_shape":
            sequence.shape
    }


    return sequence, metadata