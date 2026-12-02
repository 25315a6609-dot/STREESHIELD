import collections
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
SEQUENCE_SHAPE = (16, 128, 128, 3)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def exact_duplicate_report(files):
    groups = collections.defaultdict(list)
    for path in files:
        groups[sha256_file(path)].append(str(path))
    return {
        digest: paths
        for digest, paths in groups.items()
        if len(paths) > 1
    }


def dhash64(path):
    with Image.open(path) as image:
        gray = np.asarray(
            image.convert("L").resize(
                (9, 8),
                Image.Resampling.LANCZOS,
            ),
            dtype=np.uint8,
        )
    return np.packbits(gray[:, 1:] > gray[:, :-1]).tobytes()


def hamming_bytes(left, right):
    return sum(
        (left_byte ^ right_byte).bit_count()
        for left_byte, right_byte in zip(left, right)
    )


def near_duplicate_candidates(files, max_distance=5):
    records = []
    for path in files:
        try:
            records.append((str(path), dhash64(path)))
        except (UnidentifiedImageError, OSError, ValueError):
            continue

    candidates = []
    for index, (left_path, left_hash) in enumerate(records):
        for right_path, right_hash in records[index + 1:]:
            distance = hamming_bytes(left_hash, right_hash)
            if distance <= max_distance:
                candidates.append({
                    "distance": distance,
                    "left": left_path,
                    "right": right_path,
                })
    return candidates


def source_video_name(name):
    return os.path.splitext(str(name))[0]


def parse_fake_source_pair(fake_name):
    base_name = source_video_name(fake_name)
    parts = base_name.split("_")
    if len(parts) != 2:
        return None
    if not all(part.isdigit() for part in parts):
        return None
    return parts[0], parts[1]


def audit_source_grouping(split_root):
    split_root = Path(split_root)
    locations = collections.defaultdict(set)
    split_counts = collections.Counter()

    for split_name in ("train", "valid", "test"):
        for class_name in ("real", "fake"):
            class_path = split_root / split_name / class_name
            if not class_path.exists():
                continue
            for video_path in class_path.iterdir():
                if video_path.is_dir():
                    video_name = video_path.name
                    locations[video_name].add((split_name, class_name))
                    split_counts[split_name] += 1

    cross_split_names = []
    for video_name, found_in in locations.items():
        split_names = {item[0] for item in found_in}
        if len(split_names) > 1:
            cross_split_names.append({
                "video": video_name,
                "locations": sorted(found_in),
            })

    orphan_fake_names = []
    unrecognized_fake_names = []
    missing_real_sources = []

    real_names = {
        video_name
        for video_name, found_in in locations.items()
        if any(class_name == "real" for _, class_name in found_in)
    }

    fake_names = {
        video_name
        for video_name, found_in in locations.items()
        if any(class_name == "fake" for _, class_name in found_in)
    }

    for fake_name in sorted(fake_names):
        pair = parse_fake_source_pair(fake_name)
        if pair is None:
            unrecognized_fake_names.append(fake_name)
            continue

        missing = [
            source_name
            for source_name in pair
            if source_name not in real_names
        ]
        if missing:
            missing_real_sources.append({
                "fake": fake_name,
                "missing_real_sources": missing,
            })
            orphan_fake_names.append(fake_name)

    return {
        "real_source_names": sorted(real_names),
        "fake_source_names": sorted(fake_names),
        "cross_split_names": cross_split_names,
        "unrecognized_fake_names": unrecognized_fake_names,
        "orphan_fake_names": orphan_fake_names,
        "missing_real_sources": missing_real_sources,
        "split_video_folder_counts": dict(split_counts),
    }


def image_split_counts(image_root):
    counts = {}
    image_root = Path(image_root)
    for split_name in ("train", "valid", "test"):
        counts[split_name] = {}
        for class_name in ("real", "fake"):
            class_path = image_root / split_name / class_name
            counts[split_name][class_name] = (
                sum(
                    1
                    for path in class_path.iterdir()
                    if path.is_file()
                    and path.suffix.lower() in IMAGE_EXTENSIONS
                )
                if class_path.exists()
                else 0
            )
    return counts


def missing_processed_images(raw_root, processed_root):
    missing = []
    raw_root = Path(raw_root)
    processed_root = Path(processed_root)

    for split_name in ("train", "valid", "test"):
        for class_name in ("real", "fake"):
            raw_path = raw_root / split_name / class_name
            processed_path = processed_root / split_name / class_name

            raw_files = {
                path.name: str(path)
                for path in raw_path.iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            } if raw_path.exists() else {}

            processed_files = {
                path.name
                for path in processed_path.iterdir()
                if path.is_file()
                and path.suffix.lower() in IMAGE_EXTENSIONS
            } if processed_path.exists() else set()

            for filename in sorted(set(raw_files) - processed_files):
                missing.append({
                    "split": split_name,
                    "class": class_name,
                    "filename": filename,
                    "path": raw_files[filename],
                })
    return missing


def validate_image_files(files):
    corrupted = []
    dimensions = collections.Counter()
    for path in files:
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                dimensions[(image.width, image.height)] += 1
        except (UnidentifiedImageError, OSError, ValueError) as error:
            corrupted.append({
                "path": str(path),
                "error": str(error),
            })
    return corrupted, dict(dimensions)


def validate_original_videos(original_root):
    original_root = Path(original_root)
    corrupted = []
    counts = collections.Counter()
    properties = collections.Counter()

    for class_name in ("real", "fake"):
        class_path = original_root / class_name
        if not class_path.exists():
            continue

        for path in class_path.iterdir():
            if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
                continue

            counts[class_name] += 1
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                corrupted.append({
                    "path": str(path),
                    "error": "Could not open video",
                })
                capture.release()
                continue

            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            readable, frame = capture.read()
            capture.release()

            if not readable or frame is None:
                corrupted.append({
                    "path": str(path),
                    "error": "Could not read a frame",
                })
                continue

            properties[
                (class_name, frame_count, round(fps, 2), frame.shape[:2])
            ] += 1

    return {
        "class_counts": dict(counts),
        "corrupted": corrupted,
        "properties": {
            f"{class_name}|frames={frame_count}|fps={fps}|shape={shape}": count
            for (class_name, frame_count, fps, shape), count
            in properties.items()
        },
    }


def validate_sequences(split_root):
    split_root = Path(split_root)
    counts = collections.Counter()
    invalid = []
    exact_sequences = collections.defaultdict(list)

    for split_name in ("train", "valid", "test"):
        for class_name in ("real", "fake"):
            class_path = split_root / split_name / class_name
            if not class_path.exists():
                continue

            for path in class_path.glob("**/*.npy"):
                counts[f"{split_name}/{class_name}"] += 1
                try:
                    sequence = np.load(path, allow_pickle=False)
                    if sequence.shape != SEQUENCE_SHAPE:
                        invalid.append({
                            "path": str(path),
                            "error": f"shape={sequence.shape}",
                        })
                        continue
                    digest = hashlib.sha256(sequence.tobytes()).hexdigest()
                    exact_sequences[digest].append(str(path))
                except Exception as error:
                    invalid.append({
                        "path": str(path),
                        "error": str(error),
                    })

    duplicate_groups = {
        digest: paths
        for digest, paths in exact_sequences.items()
        if len(paths) > 1
    }

    return {
        "counts": dict(counts),
        "invalid": invalid,
        "exact_duplicate_groups": duplicate_groups,
    }
