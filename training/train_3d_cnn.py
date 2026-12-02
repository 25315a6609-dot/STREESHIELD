import json
import os
import random
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models


SEED = int(os.getenv("STREESHIELD_SEED", "42"))
random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)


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

def load_split(split_name):

    split_path = os.path.join(
        DATASET_PATH,
        split_name
    )

    sequences = []
    labels = []

    class_mapping = {
        "real": 0,
        "fake": 1
    }

    for class_name, label in class_mapping.items():

        class_path = os.path.join(
            split_path,
            class_name
        )

        if not os.path.exists(class_path):
            raise FileNotFoundError(
                f"Missing folder: {class_path}"
            )

        for video_name in sorted(
            os.listdir(class_path)
        ):

            video_path = os.path.join(
                class_path,
                video_name
            )

            if not os.path.isdir(video_path):
                continue

            for sequence_file in sorted(
                os.listdir(video_path)
            ):

                if not sequence_file.lower().endswith(".npy"):
                    continue

                sequence_path = os.path.join(
                    video_path,
                    sequence_file
                )

                sequence = np.load(
                    sequence_path,
                    allow_pickle=False
                )

                if sequence.shape != INPUT_SHAPE:

                    raise ValueError(
                        f"Invalid sequence shape: "
                        f"{sequence_path}\n"
                        f"Expected: {INPUT_SHAPE}\n"
                        f"Found: {sequence.shape}"
                    )

                sequences.append(
                    sequence.astype(np.float32)
                )

                labels.append(label)

    X = np.asarray(
        sequences,
        dtype=np.float32
    )

    y = np.asarray(
        labels,
        dtype=np.float32
    )

    return X, y


# ==================================================
# LOAD TRAINING DATA
# ==================================================

print("\n========================================")
print("       LOADING 3D CNN DATA")
print("========================================")

X_train, y_train = load_split("train")
X_valid, y_valid = load_split("valid")

print("\nTRAIN")
print("Shape :", X_train.shape)
print("REAL  :", np.sum(y_train == 0))
print("FAKE  :", np.sum(y_train == 1))

print("\nVALIDATION")
print("Shape :", X_valid.shape)
print("REAL  :", np.sum(y_valid == 0))
print("FAKE  :", np.sum(y_valid == 1))


# ==================================================
# CREATE TF.DATA DATASETS
# ==================================================

train_dataset = tf.data.Dataset.from_tensor_slices(
    (X_train, y_train)
)

train_dataset = train_dataset.shuffle(
    buffer_size=len(X_train),
    seed=SEED,
    reshuffle_each_iteration=True
)

train_dataset = train_dataset.batch(
    BATCH_SIZE
)

train_dataset = train_dataset.prefetch(
    tf.data.AUTOTUNE
)


valid_dataset = tf.data.Dataset.from_tensor_slices(
    (X_valid, y_valid)
)

valid_dataset = valid_dataset.batch(
    BATCH_SIZE
)

valid_dataset = valid_dataset.prefetch(
    tf.data.AUTOTUNE
)


# ==================================================
# BUILD COMPACT 3D CNN EXPERIMENT
# ==================================================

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


# ==================================================
# COMPILE
# ==================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


# ==================================================
# MODEL INFORMATION
# ==================================================

print("\n========================================")
print("        FINAL 3D CNN CONFIGURATION")
print("========================================")

print(
    "Input shape:",
    INPUT_SHAPE
)

print(
    "Trainable parameters:",
    model.count_params()
)

print(
    "Learning rate:",
    LEARNING_RATE
)

print(
    "Batch size:",
    BATCH_SIZE
)

print(
    "Maximum epochs:",
    EPOCHS
)


# ==================================================
# CALLBACKS
# ==================================================

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=10,
    restore_best_weights=True
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=4,
    min_lr=1e-6
)

model_checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=CHECKPOINT_PATH,
    monitor="val_loss",
    save_best_only=True,
    save_weights_only=False,
    mode="min",
    verbose=1,
)


# ==================================================
# TRAIN
# ==================================================

print("\n========================================")
print("        STARTING 3D CNN EXPERIMENT")
print("========================================")

for output_path in (HISTORY_PATH, MODEL_PATH, CHECKPOINT_PATH):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

history = model.fit(
    train_dataset,
    validation_data=valid_dataset,
    epochs=EPOCHS,
    callbacks=[
        early_stopping,
        reduce_lr,
        model_checkpoint,
    ]
)


# ==================================================
# RESULTS
# ==================================================

train_accuracy = history.history["accuracy"]
val_accuracy = history.history["val_accuracy"]

train_loss = history.history["loss"]
val_loss = history.history["val_loss"]


print("\n========================================")
print("        3D CNN TRAINING COMPLETE")
print("========================================")

print(
    "\nEpochs actually trained:",
    len(train_accuracy)
)

print(
    "Best training accuracy:",
    max(train_accuracy)
)

print(
    "Best validation accuracy:",
    max(val_accuracy)
)

print(
    "Best training loss:",
    min(train_loss)
)

print(
    "Best validation loss:",
    min(val_loss)
)

print(
    "\nFinal training accuracy:",
    train_accuracy[-1]
)

print(
    "Final validation accuracy:",
    val_accuracy[-1]
)

print(
    "Final training loss:",
    train_loss[-1]
)

print(
    "Final validation loss:",
    val_loss[-1]
)


# ==================================================
# SAVE HISTORY
# ==================================================

with open(
    HISTORY_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        history.history,
        file,
        indent=4
    )


print(
    "\nTraining history saved to:"
)

print(HISTORY_PATH)

print("\n========================================")
# ==================================================
# SAVE EXPERIMENTAL 3D CNN FOR VALIDATION
# ==================================================

model.save(MODEL_PATH)

print("\nExperimental 3D CNN candidate saved to:")
print(MODEL_PATH)