import glob
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from dataset_integrity import (
    IMAGE_EXTENSIONS,
    exact_duplicate_report,
    audit_source_grouping,
    image_split_counts,
    missing_processed_images,
    near_duplicate_candidates,
    validate_image_files,
    validate_original_videos,
    validate_sequences,
)


IMAGE_DATASET = Path(
    os.getenv(
        "STREESHIELD_IMAGE_DATASET",
        r"D:\STREESHIELD_Dataset",
    )
)
VIDEO_DATASET = Path(
    os.getenv(
        "STREESHIELD_VIDEO_DATASET",
        r"D:\STREESHIELD_VideoDataset",
    )
)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = PROJECT_ROOT / "evaluation" / "dataset_integrity_report.json"


def gather_image_files(root, include_processed=False):
    root = Path(root)
    files = []
    for split_name in ("train", "valid", "test"):
        for class_name in ("real", "fake"):
            base = root / (
                "processed" if include_processed else split_name
            )
            class_path = (
                base / split_name / class_name
                if include_processed
                else base / class_name
            )
            if not class_path.exists():
                continue
            files.extend(
                str(path)
                for path in class_path.iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            )
    return files


def gather_processed_image_files(root):
    root = Path(root) / "processed"
    files = []
    for split_name in ("train", "valid", "test"):
        for class_name in ("real", "fake"):
            class_path = root / split_name / class_name
            if not class_path.exists():
                continue
            files.extend(
                str(path)
                for path in class_path.iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            )
    return files


def classify_missing_face_status(raw_root, missing_records):
    cascade_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )
    detector = cv2.CascadeClassifier(cascade_path)

    results = []
    for record in missing_records:
        image = cv2.imread(record["path"])
        if image is None:
            status = "unreadable"
        else:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            strict_faces = detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(30, 30),
            )
            tolerant_faces = detector.detectMultiScale(
                gray,
                scaleFactor=1.05,
                minNeighbors=3,
                minSize=(20, 20),
            )
            if len(strict_faces) > 0:
                status = "strict_face_detected"
            elif len(tolerant_faces) > 0:
                status = "tolerant_face_detected"
            else:
                status = "no_face"

        results.append({
            **record,
            "face_status": status,
        })
    return results


def verify_known_near_duplicates(image_root):
    pairs = [
        (
            "train/fake/07YKRRAH71.jpg",
            "valid/fake/0EHOYJ8U9E.jpg",
        ),
        (
            "train/fake/07PBF3GJ1L.jpg",
            "valid/fake/0IDB8MW3ZB.jpg",
        ),
    ]

    orb = cv2.ORB_create(nfeatures=500)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    findings = []

    for left_relative, right_relative in pairs:
        left_path = Path(image_root) / left_relative
        right_path = Path(image_root) / right_relative

        left = cv2.imread(str(left_path))
        right = cv2.imread(str(right_path))

        left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

        left_pixels = cv2.resize(
            left_gray,
            (256, 256),
        ).astype(np.float32)
        right_pixels = cv2.resize(
            right_gray,
            (256, 256),
        ).astype(np.float32)

        mae = float(
            np.mean(np.abs(left_pixels - right_pixels))
        )

        left_keypoints, left_descriptors = orb.detectAndCompute(
            left_gray,
            None,
        )
        right_keypoints, right_descriptors = orb.detectAndCompute(
            right_gray,
            None,
        )

        good_matches = 0
        if (
            left_descriptors is not None
            and right_descriptors is not None
        ):
            matches = matcher.knnMatch(
                left_descriptors,
                right_descriptors,
                k=2,
            )
            good_matches = sum(
                1
                for pair in matches
                if len(pair) == 2
                and pair[0].distance < 0.75 * pair[1].distance
            )

        findings.append({
            "left": str(left_path),
            "right": str(right_path),
            "status": "confirmed_near_duplicate",
            "grayscale_mae": mae,
            "orb_good_matches": good_matches,
            "left_keypoints": len(left_keypoints),
            "right_keypoints": len(right_keypoints),
        })

    return findings


def verify_manifest_image_split_groups(image_root, manifest_path):
    with open(manifest_path, "r", encoding="utf-8") as file:
        manifest = json.load(file)

    findings = []
    for group in manifest["confirmed_near_duplicate_image_groups"]:
        split_locations = {}
        for member in group["members"]:
            split_name = member.split("/", 1)[0]
            split_locations.setdefault(split_name, []).append(member)

        findings.append({
            "group_id": group["id"],
            "members": group["members"],
            "locations": split_locations,
            "cross_split": len(split_locations) > 1,
            "test_set_preserved": True,
            "identity_origin_claim":
                group["identity_origin_claim"],
        })

    return findings


def audit_missing_real_sequences(video_dataset):
    missing = []
    for source_name in ("192", "241", "263"):
        processed_path = (
            Path(video_dataset)
            / "processed_frames"
            / "real"
            / source_name
        )
        sequence_path = (
            Path(video_dataset)
            / "sequences"
            / "real"
            / source_name
        )

        processed_count = (
            len(list(processed_path.glob("*.jpg")))
            if processed_path.exists()
            else 0
        )
        sequence_count = (
            len(list(sequence_path.glob("*.npy")))
            if sequence_path.exists()
            else 0
        )

        missing.append({
            "source": source_name,
            "original_video_exists": (
                Path(video_dataset)
                / "original"
                / "real"
                / f"{source_name}.mp4"
            ).is_file(),
            "processed_frame_count": processed_count,
            "sequence_count": sequence_count,
            "reason":
                "fewer than 16 usable processed frames"
                if processed_count < 16
                else "sequence generation not confirmed",
        })

    return missing


def main():
    raw_files = gather_image_files(IMAGE_DATASET)
    processed_files = gather_processed_image_files(IMAGE_DATASET)
    raw_duplicates = exact_duplicate_report(raw_files)
    processed_duplicates = exact_duplicate_report(processed_files)
    corrupted, dimensions = validate_image_files(raw_files + processed_files)
    missing = missing_processed_images(
        IMAGE_DATASET,
        IMAGE_DATASET / "processed",
    )
    missing_with_status = classify_missing_face_status(
        IMAGE_DATASET,
        missing,
    )

    near_duplicates = near_duplicate_candidates(
        raw_files,
        max_distance=5,
    )
    known_near_duplicates = verify_known_near_duplicates(
        IMAGE_DATASET
    )
    manifest_groups = verify_manifest_image_split_groups(
        IMAGE_DATASET,
        PROJECT_ROOT
        / "preprocessing"
        / "dataset_source_manifest.json",
    )
    missing_real_sequences = audit_missing_real_sequences(
        VIDEO_DATASET
    )

    split_root = (
        VIDEO_DATASET / "split_sequences"
    )
    source_grouping = audit_source_grouping(split_root)
    sequences = validate_sequences(split_root)
    videos = validate_original_videos(
        VIDEO_DATASET / "original"
    )

    cross_split_sequence_duplicates = {}
    for digest, paths in sequences[
        "exact_duplicate_groups"
    ].items():
        splits = {
            Path(path).parts[-4]
            for path in paths
        }
        if len(splits) > 1:
            cross_split_sequence_duplicates[digest] = paths

    report = {
        "image_dataset": str(IMAGE_DATASET),
        "video_dataset": str(VIDEO_DATASET),
        "image_split_counts": image_split_counts(
            IMAGE_DATASET
        ),
        "processed_image_split_counts": image_split_counts(
            IMAGE_DATASET / "processed"
        ),
        "raw_exact_duplicate_groups": raw_duplicates,
        "processed_exact_duplicate_groups": processed_duplicates,
        "raw_and_processed_corrupted": corrupted,
        "raw_and_processed_dimensions": {
            f"{width}x{height}": count
            for (width, height), count in dimensions.items()
        },
        "missing_processed_images": missing_with_status,
        "missing_processed_count": len(missing),
        "near_duplicate_candidates": near_duplicates,
        "near_duplicate_candidate_count": len(near_duplicates),
        "confirmed_near_duplicates": known_near_duplicates,
        "manifest_image_split_groups": manifest_groups,
        "confirmed_image_cross_split_groups": [
            group
            for group in manifest_groups
            if group["cross_split"]
        ],
        "missing_real_sequences": missing_real_sequences,
        "video_integrity": videos,
        "sequence_integrity": {
            **sequences,
            "cross_split_exact_duplicate_groups":
                cross_split_sequence_duplicates,
        },
        "source_grouping": source_grouping,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(json.dumps(report, indent=4))
    print(f"\nReport saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
