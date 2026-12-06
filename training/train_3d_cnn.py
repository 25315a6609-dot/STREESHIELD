import hashlib
import json
import os
import platform
import random
import time
from datetime import datetime, timezone

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models


SEED = int(os.getenv("STREESHIELD_SEED", "42"))


# ==================================================
# PATHS
# ==================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_PATH = os.getenv(
    "STREESHIELD_VIDEO_SPLIT_DATASET",
    r"D:\STREESHIELD_VideoDataset\split_sequences",
)
HISTORY_PATH = os.getenv(
    "STREESHIELD_3D_HISTORY",
    os.path.join(PROJECT_ROOT, "training", "training_3d_candidate_history.json"),
)
MODEL_PATH = os.getenv(
    "STREESHIELD_3D_OUTPUT_MODEL",
    os.path.join(PROJECT_ROOT, "models", "experimental_3d_cnn_candidate.keras"),
)
CHECKPOINT_PATH = os.getenv(
    "STREESHIELD_3D_CHECKPOINT",
    os.path.join(PROJECT_ROOT, "models", "experimental_3d_cnn_candidate_best.keras"),
)
METADATA_PATH = os.getenv(
    "STREESHIELD_3D_METADATA",
    os.path.join(PROJECT_ROOT, "training", "training_3d_candidate_metadata.json"),
)


# ==================================================
# SETTINGS
# ==================================================

INPUT_SHAPE = (16, 128, 128, 3)

EPOCHS = int(os.getenv("STREESHIELD_3D_EPOCHS", "50"))
BATCH_SIZE = 4

LEARNING_RATE = 0.0003


# ==================================================
# LOAD DATA
# ==================================================

def load_split(split_name, dataset_path=None, manifest_hasher=None):
    if split_name not in {"train", "valid"}:
        raise ValueError("split_name must be 'train' or 'valid'.")

    dataset_path = DATASET_PATH if dataset_path is None else os.fspath(dataset_path)
    split_path = os.path.join(
        dataset_path,
        split_name,
    )

    sequences = []
    labels = []

    for class_name, label in (("real", 0), ("fake", 1)):
        class_path = os.path.join(
            split_path,
            class_name,
        )

        if not os.path.isdir(class_path):
            raise FileNotFoundError(
                f"Missing class folder: {class_path}"
            )

        for video_name in sorted(os.listdir(class_path)):
            video_path = os.path.join(
                class_path,
                video_name,
            )

            if not os.path.isdir(video_path):
                continue

            for sequence_file in sorted(os.listdir(video_path)):
                if not sequence_file.lower().endswith(".npy"):
                    continue

                sequence_path = os.path.join(
                    video_path,
                    sequence_file,
                )

                sequence = np.load(sequence_path, allow_pickle=False)
                if sequence.shape != INPUT_SHAPE:
                    raise ValueError(
                        f"Invalid sequence shape: "
                        f"{sequence_path}\n"
                        f"Expected: {INPUT_SHAPE}\n"
                        f"Found: {sequence.shape}"
                    )

                sequence = np.ascontiguousarray(sequence, dtype=np.float32)
                if not np.isfinite(sequence).all():
                    raise ValueError(
                        f"Sequence contains non-finite values: {sequence_path}"
                    )
                if ((sequence < 0.0) | (sequence > 1.0)).any():
                    raise ValueError(
                        f"Sequence values must be in [0, 1]: {sequence_path}"
                    )

                if manifest_hasher is not None:
                    relative_path = os.path.relpath(
                        sequence_path,
                        dataset_path,
                    ).replace(os.sep, "/")
                    manifest_hasher.update(relative_path.encode("utf-8"))
                    manifest_hasher.update(b"\0")
                    manifest_hasher.update(sequence.tobytes(order="C"))
                    manifest_hasher.update(b"\0")

                sequences.append(sequence)
                labels.append(label)

    if not sequences:
        raise ValueError(f"No valid sequences found in {split_path}.")

    X = np.asarray(
        sequences,
        dtype=np.float32,
    )
    y = np.asarray(
        labels,
        dtype=np.float32,
    )

    if len(np.unique(y)) != 2:
        raise ValueError(
            f"Both REAL and FAKE sequences are required in {split_path}."
        )

    return X, y


def validate_output_paths(output_paths):
    normalized_paths = [os.path.normcase(os.path.abspath(path)) for path in output_paths]
    if len(set(normalized_paths)) != len(normalized_paths):
        raise ValueError("Training output paths must be distinct.")

    for output_path in output_paths:
        if os.path.lexists(output_path):
            raise FileExistsError(
                f"Refusing to overwrite existing training output: {output_path}"
            )


def build_model():
    model = models.Sequential([
        layers.Input(shape=INPUT_SHAPE),
        layers.Conv3D(16, (3, 3, 3), padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling3D(pool_size=(2, 2, 2)),
        layers.Conv3D(32, (3, 3, 3), padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling3D(pool_size=(2, 2, 2)),
        layers.Conv3D(64, (3, 3, 3), padding="same", use_bias=False),
        layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.MaxPooling3D(pool_size=(2, 2, 2)),
        layers.GlobalAveragePooling3D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.5),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    if EPOCHS <= 0:
        raise ValueError("STREESHIELD_3D_EPOCHS must be a positive integer.")

    output_paths = (HISTORY_PATH, MODEL_PATH, CHECKPOINT_PATH, METADATA_PATH)
    validate_output_paths(output_paths)

    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)
    if os.getenv("STREESHIELD_DETERMINISTIC", "1") != "0":
        tf.config.experimental.enable_op_determinism()

    print("\n========================================")
    print("       LOADING 3D CNN DATA")
    print("========================================")
    dataset_hasher = hashlib.sha256()
    X_train, y_train = load_split(
        "train",
        manifest_hasher=dataset_hasher,
    )
    X_valid, y_valid = load_split(
        "valid",
        manifest_hasher=dataset_hasher,
    )
    for output_path in output_paths:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    print("\nTRAIN")
    print("Shape :", X_train.shape)
    print("REAL  :", np.sum(y_train == 0))
    print("FAKE  :", np.sum(y_train == 1))
    print("\nVALIDATION")
    print("Shape :", X_valid.shape)
    print("REAL  :", np.sum(y_valid == 0))
    print("FAKE  :", np.sum(y_valid == 1))

    train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
    train_dataset = train_dataset.shuffle(
        buffer_size=len(X_train),
        seed=SEED,
        reshuffle_each_iteration=True,
    ).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    valid_dataset = tf.data.Dataset.from_tensor_slices((X_valid, y_valid))
    valid_dataset = valid_dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    model = build_model()
    print("\n========================================")
    print("        FINAL 3D CNN CONFIGURATION")
    print("========================================")
    print("Input shape:", INPUT_SHAPE)
    print("Trainable parameters:", model.count_params())
    print("Learning rate:", LEARNING_RATE)
    print("Batch size:", BATCH_SIZE)
    print("Maximum epochs:", EPOCHS)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=CHECKPOINT_PATH,
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=False,
            mode="min",
            verbose=1,
        ),
    ]

    started_at = datetime.now(timezone.utc)
    start_time = time.monotonic()
    print("\n========================================")
    print("        STARTING 3D CNN EXPERIMENT")
    print("========================================")
    history = model.fit(
        train_dataset,
        validation_data=valid_dataset,
        epochs=EPOCHS,
        callbacks=callbacks,
    )
    duration_seconds = time.monotonic() - start_time
    completed_at = datetime.now(timezone.utc)

    model.save(MODEL_PATH)
    with open(HISTORY_PATH, "w", encoding="utf-8") as file:
        json.dump(history.history, file, indent=4)

    metadata = {
        "architecture": "compact_3d_cnn_candidate",
        "seed": SEED,
        "dataset_path": os.path.abspath(DATASET_PATH),
        "dataset_content_sha256": dataset_hasher.hexdigest(),
        "dataset_hash_scope": (
            "ordered train and valid .npy model inputs as contiguous float32 "
            "arrays, with relative paths included"
        ),
        "input_shape": list(INPUT_SHAPE),
        "train_samples": int(len(y_train)),
        "train_class_counts": {
            "real": int(np.sum(y_train == 0)),
            "fake": int(np.sum(y_train == 1)),
        },
        "validation_samples": int(len(y_valid)),
        "validation_class_counts": {
            "real": int(np.sum(y_valid == 0)),
            "fake": int(np.sum(y_valid == 1)),
        },
        "epochs_requested": EPOCHS,
        "epochs_completed": len(history.history["accuracy"]),
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "parameter_count": int(model.count_params()),
        "model_output_path": os.path.abspath(MODEL_PATH),
        "checkpoint_output_path": os.path.abspath(CHECKPOINT_PATH),
        "history_output_path": os.path.abspath(HISTORY_PATH),
        "started_at_utc": started_at.isoformat(),
        "completed_at_utc": completed_at.isoformat(),
        "duration_seconds": duration_seconds,
        "environment": {
            "python": platform.python_version(),
            "tensorflow": tf.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "processor": platform.processor(),
            "gpus": [
                device.name
                for device in tf.config.list_physical_devices("GPU")
            ],
        },
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\n3D CNN training complete.")
    print("Experimental candidate saved to:", MODEL_PATH)
    print("Training history saved to:", HISTORY_PATH)
    print("Run metadata saved to:", METADATA_PATH)


if __name__ == "__main__":
    main()