import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import tensorflow as tf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FREEZE_RECORD = PROJECT_ROOT / "evaluation" / "frozen_image_candidate.json"
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "evaluation" / "image_candidate_preserved_test_once.json"
)
ONE_TIME_STARTED_PATH = DEFAULT_OUTPUT.with_suffix(
    DEFAULT_OUTPUT.suffix + ".started"
)
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
THRESHOLD = 0.5
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.binary_metrics import calculate_binary_metrics


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def normalize_membership(paths):
    return {
        normalize_relative_path(path)
        for path in paths
    }


def normalize_relative_path(path):
    return str(path).replace("\\", "/").casefold()


def verify_test_membership(dataset_root, dataset_manifest):
    test_root = dataset_root / "test"
    if not test_root.is_dir():
        raise FileNotFoundError(f"Preserved test directory not found: {test_root}")
    if dataset_manifest.get("test_membership_preserved") is not True:
        raise ValueError("Dataset manifest does not confirm preserved test membership.")
    if dataset_manifest.get("test_content_preserved") is not True:
        raise ValueError("Dataset manifest does not confirm preserved test content.")

    expected = dataset_manifest.get("test_membership")
    if not isinstance(expected, list) or not expected:
        raise ValueError("Dataset manifest has no preserved test membership list.")

    expected_by_path = {}
    for relative_path in expected:
        if not isinstance(relative_path, str) or not relative_path:
            raise ValueError(
                f"Invalid preserved test membership path: {relative_path!r}"
            )
        normalized_path = normalize_relative_path(relative_path)
        if normalized_path in expected_by_path:
            raise ValueError(
                f"Duplicate preserved test membership path: {relative_path}"
            )
        expected_by_path[normalized_path] = relative_path

    actual_paths = sorted(
        path.relative_to(dataset_root).as_posix()
        for path in test_root.rglob("*")
        if path.is_file() and path.suffix.casefold() in IMAGE_EXTENSIONS
    )
    actual_by_path = {}
    for relative_path in actual_paths:
        normalized_path = normalize_relative_path(relative_path)
        if normalized_path in actual_by_path:
            raise ValueError(
                "Ambiguous test files have the same normalized path: "
                f"{actual_by_path[normalized_path]} and {relative_path}"
            )
        actual_by_path[normalized_path] = relative_path

    missing_paths = sorted(
        expected_by_path[path]
        for path in expected_by_path.keys() - actual_by_path.keys()
    )
    if missing_paths:
        raise FileNotFoundError(
            f"Preserved test file is missing: {missing_paths[0]}"
        )
    unexpected_paths = sorted(
        path
        for path in actual_paths
        if normalize_relative_path(path) not in expected_by_path
    )
    if unexpected_paths:
        raise ValueError(
            f"Test image is not in preserved manifest: {unexpected_paths[0]}"
        )

    file_records = dataset_manifest.get("files")
    if not isinstance(file_records, list):
        first_path = actual_paths[0]
        raise ValueError(
            f"Dataset manifest has no per-file hash records for test image "
            f"'{first_path}'."
        )

    records_by_path = {}
    for index, record in enumerate(file_records):
        if not isinstance(record, dict):
            raise ValueError(
                f"Invalid manifest file record {index}; cannot verify test "
                f"image '{actual_paths[0]}'."
            )
        relative_path = record.get("output_relative_path")
        if relative_path is None:
            continue
        if not isinstance(relative_path, str) or not relative_path:
            raise ValueError(
                f"Invalid output_relative_path in manifest file record {index}; "
                f"cannot verify test image '{actual_paths[0]}'."
            )
        normalized_path = normalize_relative_path(relative_path)
        if normalized_path in records_by_path:
            if normalized_path in expected_by_path:
                relative_path = expected_by_path[normalized_path]
            raise ValueError(
                f"Duplicate manifest entries for file '{relative_path}'."
            )
        records_by_path[normalized_path] = record

    for relative_path in actual_paths:
        normalized_path = normalize_relative_path(relative_path)
        record = records_by_path.get(normalized_path)
        if record is None:
            raise ValueError(
                f"Missing manifest hash entry for test file '{relative_path}'."
            )
        expected_hash = record.get("output_sha256")
        if (
            not isinstance(expected_hash, str)
            or len(expected_hash) != 64
            or any(character not in "0123456789abcdefABCDEF"
                   for character in expected_hash)
        ):
            raise ValueError(
                f"Missing or invalid output_sha256 for test file "
                f"'{relative_path}'."
            )
        try:
            actual_hash = sha256_file(dataset_root / Path(relative_path))
        except FileNotFoundError as error:
            raise FileNotFoundError(
                f"Preserved test file disappeared while hashing: "
                f"{relative_path}"
            ) from error
        if actual_hash != expected_hash.casefold():
            raise ValueError(
                f"SHA-256 mismatch for preserved test file '{relative_path}'."
            )

    return actual_paths


def validate_frozen_evaluation_inputs(
    freeze_path,
    dataset_root,
    output_path,
    started_path,
):
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite test evaluation: {output_path}")
    if started_path.exists():
        raise FileExistsError(
            f"A preserved-test evaluation was already started: {started_path}"
        )
    if not freeze_path.is_file():
        raise FileNotFoundError(f"Frozen-candidate record not found: {freeze_path}")

    freeze = read_json(freeze_path)
    if freeze.get("status") != (
        "frozen_for_one_time_preserved_test_evaluation_not_promoted"
    ):
        raise ValueError("Candidate is not frozen for this one-time evaluation.")
    model_path = PROJECT_ROOT / freeze["model_path"]
    if not model_path.is_file():
        raise FileNotFoundError(f"Frozen image model not found: {model_path}")
    model_hash = sha256_file(model_path)
    if model_hash != freeze.get("model_sha256"):
        raise ValueError("Frozen image model hash changed after candidate selection.")

    validation_path = PROJECT_ROOT / freeze["validation_report_path"]
    if not validation_path.is_file():
        raise FileNotFoundError(f"Validation report not found: {validation_path}")
    if sha256_file(validation_path) != freeze.get("validation_report_sha256"):
        raise ValueError("Validation report changed after candidate selection.")
    validation = read_json(validation_path)
    if validation.get("model_sha256") != model_hash:
        raise ValueError("Frozen model hash differs from the validation report.")
    if validation.get("dataset_manifest_sha256") != freeze.get(
        "dataset_manifest_sha256"
    ):
        raise ValueError("Frozen dataset manifest hash differs from validation.")

    manifest_path = dataset_root / "dataset_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")
    manifest_hash = sha256_file(manifest_path)
    if manifest_hash != freeze.get("dataset_manifest_sha256"):
        raise ValueError("Dataset manifest changed after candidate selection.")
    dataset_manifest = read_json(manifest_path)
    test_paths = verify_test_membership(dataset_root, dataset_manifest)
    return freeze, model_path, manifest_hash, test_paths


def evaluate_once(
    freeze_path,
    dataset_root,
    output_path,
    acknowledge_non_independent_test,
):
    if not acknowledge_non_independent_test:
        raise ValueError(
            "Pass --acknowledge-non-independent-test to confirm this test set "
            "cannot be claimed as source/identity independent."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    freeze, model_path, manifest_hash, test_paths = (
        validate_frozen_evaluation_inputs(
            freeze_path,
            dataset_root,
            output_path,
            ONE_TIME_STARTED_PATH,
        )
    )

    model = tf.keras.models.load_model(model_path, compile=False)
    if tuple(model.input_shape) != (None, 128, 128, 3):
        raise ValueError(f"Unexpected image-model input shape: {model.input_shape}")
    if tuple(model.output_shape) != (None, 1):
        raise ValueError(f"Unexpected image-model output shape: {model.output_shape}")

    test_root = dataset_root / "test"
    dataset = tf.keras.utils.image_dataset_from_directory(
        test_root,
        labels="inferred",
        label_mode="binary",
        class_names=["real", "fake"],
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    if len(dataset.file_paths) != len(test_paths):
        raise ValueError("Loaded test dataset differs from preserved membership.")
    if normalize_membership(
        Path(path).relative_to(dataset_root).as_posix()
        for path in dataset.file_paths
    ) != normalize_membership(test_paths):
        raise ValueError("Loaded test file order/membership differs from manifest.")

    def normalize_images(images, labels):
        return tf.cast(images, tf.float32) / 255.0, labels

    dataset = dataset.map(
        normalize_images,
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)

    started_record = {
        "status": "test_inference_started",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_sha256": freeze["model_sha256"],
        "dataset_manifest_sha256": manifest_hash,
        "test_membership_count": len(test_paths),
    }
    with ONE_TIME_STARTED_PATH.open("x", encoding="utf-8") as file:
        json.dump(started_record, file, indent=2)
        file.write("\n")

    true_labels = np.concatenate([
        labels.numpy().reshape(-1)
        for _, labels in dataset
    ]).astype(np.int32)
    probabilities = np.asarray(
        model.predict(dataset, verbose=0),
        dtype=np.float64,
    ).reshape(-1)
    if len(true_labels) != len(test_paths) or len(probabilities) != len(test_paths):
        raise ValueError("Test labels, predictions, and membership differ in size.")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("Frozen model returned invalid probabilities.")

    predicted_labels = (probabilities >= THRESHOLD).astype(np.int32)
    metrics = calculate_binary_metrics(
        true_labels,
        predicted_labels,
        probabilities,
    )
    membership_digest = hashlib.sha256(
        "\n".join(sorted(normalize_membership(test_paths))).encode("utf-8")
    ).hexdigest()
    result = {
        "evaluation_status": (
            "single_controlled_preserved_test_evaluation_exploratory_not_independent"
        ),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": freeze["model_path"],
        "model_sha256": freeze["model_sha256"],
        "frozen_candidate_record": freeze_path.resolve().relative_to(
            PROJECT_ROOT
        ).as_posix(),
        "dataset_root": str(dataset_root.resolve()),
        "dataset_manifest_sha256": manifest_hash,
        "test_membership_sha256": membership_digest,
        "sample_count": len(test_paths),
        "class_counts": {
            "real": int(np.count_nonzero(true_labels == 0)),
            "fake": int(np.count_nonzero(true_labels == 1)),
        },
        "threshold": THRESHOLD,
        "metrics": metrics,
        "independent_evaluation": False,
        "independence_limitation": (
            "Known image-level duplicate groups were reviewed and training-side "
            "members were quarantined, but source/identity provenance is "
            "unavailable. The preserved test split has prior historical use, "
            "so this result is exploratory and not an independent estimate."
        ),
        "calibration_interpretation": (
            "Brier score uses P(FAKE); expected calibration error uses top-label "
            "confidence in 10 equal-width bins. These are descriptive only; "
            "no threshold or calibration parameters were fitted."
        ),
    }
    with output_path.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    started_record["status"] = "test_inference_completed"
    started_record["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    with ONE_TIME_STARTED_PATH.open("w", encoding="utf-8") as file:
        json.dump(started_record, file, indent=2)
        file.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the frozen image candidate once on preserved test data. "
            "The result is exploratory, not source/identity independent."
        )
    )
    parser.add_argument(
        "--freeze-record",
        type=Path,
        default=DEFAULT_FREEZE_RECORD,
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(r"D:\STREESHIELD_Dataset\processed_leakage_aware"),
    )
    parser.add_argument(
        "--acknowledge-non-independent-test",
        action="store_true",
        help="Confirm that the result must not be described as independent.",
    )
    args = parser.parse_args()
    result = evaluate_once(
        args.freeze_record,
        args.dataset_root,
        DEFAULT_OUTPUT,
        args.acknowledge_non_independent_test,
    )
    print(json.dumps(result, indent=2))
    print(f"\nOne-time evaluation saved to: {DEFAULT_OUTPUT}")


if __name__ == "__main__":
    main()
