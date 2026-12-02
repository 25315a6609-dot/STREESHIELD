import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import cv2


DEFAULT_SOURCE_ROOT = Path(
    os.environ.get("STREESHIELD_RAW_DATASET", r"D:\STREESHIELD_Dataset")
)
SPLITS = ("train", "valid", "test")
DEFAULT_SPLITS = ("train", "valid")
CLASSES = ("real", "fake")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def create_face_detector():
    cascade_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )
    detector = cv2.CascadeClassifier(cascade_path)
    if detector.empty():
        raise RuntimeError(f"Could not load Haar Cascade: {cascade_path}")
    return detector


def process_image(input_path, output_path, face_detector):
    try:
        image = cv2.imread(str(input_path))
        if image is None:
            return "failed", "cv2.imread could not decode the image."

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30),
        )
        if len(faces) == 0:
            return "no_face", "No face detected by the configured Haar cascade."

        x, y, width, height = max(
            faces,
            key=lambda face: face[2] * face[3],
        )
        face = image[y:y + height, x:x + width]
        if face.size == 0:
            return "failed", "Detected face produced an empty crop."

        resized_face = cv2.resize(face, (128, 128))
        if not cv2.imwrite(str(output_path), resized_face):
            return "failed", "cv2.imwrite returned false."
    except (cv2.error, OSError, ValueError) as error:
        return "failed", f"{type(error).__name__}: {error}"

    return "processed", None


def _is_within(path, parent):
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def process_dataset(
    source_root,
    output_root,
    report_path,
    splits=DEFAULT_SPLITS,
    face_detector=None,
):
    source_root = Path(source_root)
    output_root = Path(output_root)
    report_path = Path(report_path)
    selected_splits = tuple(splits)
    if not selected_splits or any(split not in SPLITS for split in selected_splits):
        raise ValueError(f"Splits must be selected from {SPLITS}.")
    if not source_root.is_dir():
        raise FileNotFoundError(f"Raw dataset root not found: {source_root}")
    if output_root.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing processed dataset: {output_root}"
        )
    if report_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing outcome report: {report_path}"
        )

    source_folders = [
        source_root / split / class_name
        for split in selected_splits
        for class_name in CLASSES
    ]
    for source_folder in source_folders:
        if not source_folder.is_dir():
            raise FileNotFoundError(
                f"Raw dataset folder not found: {source_folder}"
            )
        if _is_within(output_root, source_folder):
            raise ValueError(
                "Processed output must not be inside a raw split/class folder."
            )
        if _is_within(report_path, source_folder):
            raise ValueError(
                "Outcome report must not be written inside a raw split/class folder."
            )

    if face_detector is None:
        face_detector = create_face_detector()

    output_root.mkdir(parents=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {
        "total": 0,
        "processed": 0,
        "no_face": 0,
        "failed": 0,
    }

    with report_path.open("x", encoding="utf-8") as report:
        report.write(json.dumps({
            "record_type": "run_started",
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_root": str(source_root.resolve()),
            "output_root": str(output_root.resolve()),
            "splits": list(selected_splits),
        }) + "\n")
        report.flush()

        for split in selected_splits:
            for class_name in CLASSES:
                source_folder = source_root / split / class_name
                output_folder = output_root / split / class_name
                output_folder.mkdir(parents=True, exist_ok=True)
                image_paths = sorted(
                    path
                    for path in source_folder.iterdir()
                    if path.is_file()
                    and path.suffix.casefold() in IMAGE_EXTENSIONS
                )

                for input_path in image_paths:
                    output_path = output_folder / input_path.name
                    status, error = process_image(
                        input_path,
                        output_path,
                        face_detector,
                    )
                    counts["total"] += 1
                    counts[status] += 1
                    record = {
                        "record_type": "image_outcome",
                        "recorded_at_utc": datetime.now(
                            timezone.utc
                        ).isoformat(),
                        "source_path": input_path.relative_to(
                            source_root
                        ).as_posix(),
                        "output_path": output_path.relative_to(
                            output_root
                        ).as_posix(),
                        "status": status,
                        "error": error,
                    }
                    report.write(json.dumps(record) + "\n")
                    report.flush()
                    if error:
                        print(f"{status}: {record['source_path']} - {error}")

        summary = {
            "record_type": "run_completed",
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            **counts,
            "outcome_report": str(report_path.resolve()),
        }
        report.write(json.dumps(summary) + "\n")
        report.flush()

    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Create a new face-cropped dataset copy and persist a JSONL outcome "
            "for every processed, no-face, or failed image."
        )
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=DEFAULT_SOURCE_ROOT,
        help="Raw dataset root; defaults to STREESHIELD_RAW_DATASET.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=os.environ.get("STREESHIELD_PROCESSED_DATASET"),
        help=(
            "New output directory. Required to avoid overwriting the existing "
            "processed dataset."
        ),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=os.environ.get("STREESHIELD_PREPROCESSING_REPORT"),
        help="JSONL outcome path; defaults to <output-root>/preprocessing_outcomes.jsonl.",
    )
    parser.add_argument(
        "--include-test",
        action="store_true",
        help="Also process test images into the new output copy.",
    )
    args = parser.parse_args()
    if args.output_root is None:
        parser.error(
            "Provide --output-root or set STREESHIELD_PROCESSED_DATASET; "
            "the existing processed tree is never the default output."
        )

    report_path = args.report or (
        args.output_root / "preprocessing_outcomes.jsonl"
    )
    selected_splits = (
        ("train", "valid", "test")
        if args.include_test
        else DEFAULT_SPLITS
    )
    process_dataset(
        args.source_root,
        args.output_root,
        report_path,
        splits=selected_splits,
    )


if __name__ == "__main__":
    main()
