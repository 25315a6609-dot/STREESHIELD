import hashlib
import json
import os
import sys

import numpy as np
import tensorflow as tf


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from evaluation.binary_metrics import calculate_binary_metrics


DATASET_ROOT = os.getenv(
    "STREESHIELD_IMAGE_DATASET",
    r"D:\STREESHIELD_Dataset\processed_leakage_aware",
)
MODEL_PATH = os.getenv(
    "STREESHIELD_IMAGE_OUTPUT_MODEL",
    os.path.join(
        PROJECT_ROOT,
        "models",
        "basic_cnn_leakage_aware_candidate.keras",
    ),
)
OUTPUT_PATH = os.getenv(
    "STREESHIELD_IMAGE_VALIDATION_METRICS",
    os.path.join(
        PROJECT_ROOT,
        "evaluation",
        "leakage_aware_validation_metrics.json",
    ),
)
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
THRESHOLD = 0.5


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_validation(model_path, dataset_root):
    validation_path = os.path.join(dataset_root, "valid")
    manifest_path = os.path.join(dataset_root, "dataset_manifest.json")
    if not os.path.isdir(validation_path):
        raise FileNotFoundError(
            f"Validation directory not found: {validation_path}"
        )
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(
            f"Dataset provenance manifest not found: {manifest_path}"
        )
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Image model not found: {model_path}")

    model = tf.keras.models.load_model(model_path, compile=False)
    if tuple(model.input_shape) != (None, 128, 128, 3):
        raise ValueError(
            f"Unexpected image-model input shape: {model.input_shape}"
        )
    if tuple(model.output_shape) != (None, 1):
        raise ValueError(
            f"Unexpected image-model output shape: {model.output_shape}"
        )

    dataset = tf.keras.utils.image_dataset_from_directory(
        validation_path,
        labels="inferred",
        label_mode="binary",
        class_names=["real", "fake"],
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    file_count = len(dataset.file_paths)

    def normalize_images(images, labels):
        return tf.cast(images, tf.float32) / 255.0, labels

    dataset = dataset.map(
        normalize_images,
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)

    true_labels = np.concatenate(
        [labels.numpy().reshape(-1) for _, labels in dataset]
    ).astype(np.int32)
    probabilities = np.asarray(
        model.predict(dataset, verbose=0),
        dtype=np.float64,
    ).reshape(-1)

    if len(true_labels) != file_count or len(probabilities) != file_count:
        raise ValueError(
            "Validation labels, predictions, and file membership differ in size."
        )
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0.0) | (probabilities > 1.0)
    ):
        raise ValueError("The image model returned invalid probabilities.")

    predicted_labels = (probabilities >= THRESHOLD).astype(np.int32)
    metrics = calculate_binary_metrics(
        true_labels,
        predicted_labels,
        probabilities,
    )
    with open(manifest_path, "rb") as manifest_file:
        manifest_hash = hashlib.sha256(manifest_file.read()).hexdigest()

    return {
        "evaluation_status": (
            "validation_only_used_for_checkpoint_selection_not_independent"
        ),
        "dataset_root": os.path.abspath(dataset_root),
        "dataset_manifest_sha256": manifest_hash,
        "model_path": os.path.abspath(model_path),
        "model_sha256": sha256_file(model_path),
        "sample_count": file_count,
        "class_counts": {
            "real": int(np.count_nonzero(true_labels == 0)),
            "fake": int(np.count_nonzero(true_labels == 1)),
        },
        "threshold": THRESHOLD,
        "metrics": metrics,
    }


def main():
    if os.path.exists(OUTPUT_PATH):
        raise FileExistsError(
            f"Refusing to overwrite existing validation metrics: {OUTPUT_PATH}"
        )

    result = evaluate_validation(MODEL_PATH, DATASET_ROOT)
    os.makedirs(os.path.dirname(os.path.abspath(OUTPUT_PATH)), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=2)

    print(json.dumps(result, indent=2))
    print(f"\nValidation metrics saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
