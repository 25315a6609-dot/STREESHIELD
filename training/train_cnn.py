import json
import os
import random
import sys
import hashlib
import time

if any(argument in {"-h", "--help"} for argument in sys.argv[1:]):
    print(
        "This script starts training when run. Configure it with "
        "STREESHIELD_IMAGE_* environment variables."
    )
    raise SystemExit(0)

import numpy as np
import tensorflow as tf


SEED = int(os.getenv("STREESHIELD_SEED", "42"))
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)
if os.getenv("STREESHIELD_DETERMINISTIC", "1") != "0":
    tf.config.experimental.enable_op_determinism()


# --------------------------------------------------
# PATHS
# --------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.basic_cnn import build_basic_cnn

MODEL_PATH = os.getenv("STREESHIELD_IMAGE_MODEL")
DATASET_PATH = os.getenv(
    "STREESHIELD_IMAGE_DATASET",
    r"D:\STREESHIELD_Dataset\processed_leakage_aware",
)
HISTORY_PATH = os.getenv(
    "STREESHIELD_IMAGE_HISTORY",
    os.path.join(
        PROJECT_ROOT,
        "training",
        "training_history_leakage_aware_candidate.json",
    ),
)
TRAINED_MODEL_PATH = os.getenv(
    "STREESHIELD_IMAGE_OUTPUT_MODEL",
    os.path.join(
        PROJECT_ROOT,
        "models",
        "basic_cnn_leakage_aware_candidate.keras",
    ),
)
CHECKPOINT_PATH = os.getenv(
    "STREESHIELD_IMAGE_CHECKPOINT",
    os.path.join(
        PROJECT_ROOT,
        "models",
        "basic_cnn_leakage_aware_candidate_best.keras",
    ),
)
METADATA_PATH = os.getenv(
    "STREESHIELD_IMAGE_METADATA",
    os.path.join(
        PROJECT_ROOT,
        "training",
        "image_leakage_aware_candidate_metadata.json",
    ),
)


# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = int(os.getenv("STREESHIELD_IMAGE_EPOCHS", "30"))
AUGMENTATION = os.getenv(
    "STREESHIELD_IMAGE_AUGMENTATION",
    "horizontal_flip",
).strip().lower()

if AUGMENTATION not in {"none", "horizontal_flip"}:
    raise ValueError(
        "STREESHIELD_IMAGE_AUGMENTATION must be 'none' or 'horizontal_flip'."
    )

for output_path in (
    TRAINED_MODEL_PATH,
    CHECKPOINT_PATH,
    HISTORY_PATH,
    METADATA_PATH,
):
    if os.path.exists(output_path):
        raise FileExistsError(
            f"Refusing to overwrite existing training output: {output_path}"
        )

DATASET_MANIFEST_PATH = os.path.join(DATASET_PATH, "dataset_manifest.json")
if not os.path.isfile(DATASET_MANIFEST_PATH):
    raise FileNotFoundError(
        f"Dataset provenance manifest not found: {DATASET_MANIFEST_PATH}"
    )

with open(DATASET_MANIFEST_PATH, "rb") as manifest_file:
    DATASET_MANIFEST_SHA256 = hashlib.sha256(
        manifest_file.read()
    ).hexdigest()


# --------------------------------------------------
# BUILD OR LOAD CNN
# --------------------------------------------------

if MODEL_PATH:
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Requested image model does not exist: {MODEL_PATH}"
        )
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print(f"CNN model loaded from: {MODEL_PATH}")
else:
    model = build_basic_cnn()
    print("CNN model initialized from the project architecture.")

print("Model input shape :", model.input_shape)
print("Model output shape:", model.output_shape)


# --------------------------------------------------
# COMPILE CNN
# --------------------------------------------------

model.compile(
    optimizer=tf.keras.optimizers.Adam(),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("CNN compiled successfully.")


# --------------------------------------------------
# LOAD TRAINING DATA
# --------------------------------------------------

train_dataset = tf.keras.utils.image_dataset_from_directory(
    rf"{DATASET_PATH}\train",
    labels="inferred",
    label_mode="binary",
    class_names=["real", "fake"],
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True,
    seed=SEED
)


# --------------------------------------------------
# LOAD VALIDATION DATA
# --------------------------------------------------

valid_dataset = tf.keras.utils.image_dataset_from_directory(
    rf"{DATASET_PATH}\valid",
    labels="inferred",
    label_mode="binary",
    class_names=["real", "fake"],
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# --------------------------------------------------
# NORMALIZE IMAGES
# --------------------------------------------------

def normalize_images(images, labels):
    images = tf.cast(images, tf.float32) / 255.0
    return images, labels


def augment_images(images, labels):
    images = tf.image.random_flip_left_right(images)
    return images, labels


train_dataset = train_dataset.map(
    normalize_images,
    num_parallel_calls=tf.data.AUTOTUNE
)

if AUGMENTATION == "horizontal_flip":
    train_dataset = train_dataset.map(
        augment_images,
        num_parallel_calls=tf.data.AUTOTUNE
    )

valid_dataset = valid_dataset.map(
    normalize_images,
    num_parallel_calls=tf.data.AUTOTUNE
)

# --------------------------------------------------
# PREFETCH DATA
# --------------------------------------------------

train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)
valid_dataset = valid_dataset.prefetch(tf.data.AUTOTUNE)


# --------------------------------------------------
# VERIFY DATASET
# --------------------------------------------------

print("\n========== DATASET INFORMATION ==========")

print("Class names  : ['real', 'fake']")
print("Batch size   :", BATCH_SIZE)
print("Image size   :", IMAGE_SIZE)
print("Augmentation :", AUGMENTATION)
print("Dataset      :", DATASET_PATH)

for images, labels in train_dataset.take(1):

    print("\n========== FIRST TRAINING BATCH ==========")
    print("Image shape  :", images.shape)
    print("Label shape  :", labels.shape)
    print("Data type    :", images.dtype)
    print("Min pixel    :", tf.reduce_min(images).numpy())
    print("Max pixel    :", tf.reduce_max(images).numpy())


# --------------------------------------------------
# TRAIN CNN
# --------------------------------------------------

print("\n========================================")
print("          STARTING CNN TRAINING")
print("========================================")

os.makedirs(
    os.path.dirname(HISTORY_PATH),
    exist_ok=True,
)
os.makedirs(
    os.path.dirname(CHECKPOINT_PATH),
    exist_ok=True,
)
os.makedirs(
    os.path.dirname(TRAINED_MODEL_PATH),
    exist_ok=True,
)
os.makedirs(
    os.path.dirname(METADATA_PATH),
    exist_ok=True,
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    ),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=CHECKPOINT_PATH,
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=False,
        mode="min",
    ),
]

training_started_at = time.perf_counter()
history = model.fit(
    train_dataset,
    validation_data=valid_dataset,
    epochs=EPOCHS,
    callbacks=callbacks,
)
training_duration_seconds = time.perf_counter() - training_started_at


# --------------------------------------------------
# TRAINING RESULTS
# --------------------------------------------------

print("\n========================================")
print("          CNN TRAINING COMPLETE")
print("========================================")

print("\nFinal training accuracy:",
      history.history["accuracy"][-1])

print("Final validation accuracy:",
      history.history["val_accuracy"][-1])

print("Final training loss:",
      history.history["loss"][-1])

print("Final validation loss:",
      history.history["val_loss"][-1])


# --------------------------------------------------
# SAVE TRAINING HISTORY
# --------------------------------------------------

with open(HISTORY_PATH, "w") as file:
    json.dump(history.history, file, indent=4)

print("\nTraining history saved successfully.")
print("Saved to:", HISTORY_PATH)
# --------------------------------------------------
# SAVE TRAINED CNN MODEL
# --------------------------------------------------

model.save(TRAINED_MODEL_PATH)

print("\nTrained CNN model saved successfully.")
print("Saved to:", TRAINED_MODEL_PATH)

selected_epoch = min(
    range(len(history.history["val_loss"])),
    key=history.history["val_loss"].__getitem__,
)
metadata = {
    "evaluation_status": "training_only_no_test_evaluation",
    "dataset_root": DATASET_PATH,
    "dataset_manifest": DATASET_MANIFEST_PATH,
    "dataset_manifest_sha256": DATASET_MANIFEST_SHA256,
    "seed": SEED,
    "deterministic_ops": os.getenv("STREESHIELD_DETERMINISTIC", "1") != "0",
    "input_shape": [128, 128, 3],
    "batch_size": BATCH_SIZE,
    "maximum_epochs": EPOCHS,
    "epochs_run": len(history.history["loss"]),
    "selected_epoch": selected_epoch + 1,
    "checkpoint_selection": "minimum validation loss",
    "augmentation": AUGMENTATION,
    "warm_start_model": MODEL_PATH,
    "model_path": TRAINED_MODEL_PATH,
    "checkpoint_path": CHECKPOINT_PATH,
    "history_path": HISTORY_PATH,
    "duration_seconds": round(training_duration_seconds, 2),
    "tensorflow_version": tf.__version__,
    "numpy_version": np.__version__,
}

with open(METADATA_PATH, "w", encoding="utf-8") as metadata_file:
    json.dump(metadata, metadata_file, indent=2)

print("Experiment metadata saved to:", METADATA_PATH)