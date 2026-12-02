import json
import os
import numpy as np
import tensorflow as tf

from binary_metrics import calculate_binary_metrics


# ==================================================
# PATHS
# ==================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.getenv(
    "STREESHIELD_3D_MODEL",
    os.path.join(PROJECT_ROOT, "models", "trained_3d_cnn.keras"),
)

DATASET_PATH = os.getenv("STREESHIELD_3D_EVALUATION_DATASET")
if not DATASET_PATH:
    raise RuntimeError(
        "Set STREESHIELD_3D_EVALUATION_DATASET to a fresh source-independent "
        "video dataset root containing test/real and test/fake. The current "
        "small test split must not be reused for final evaluation."
    )

OUTPUT_PATH = os.getenv(
    "STREESHIELD_3D_METRICS",
    os.path.join(
        PROJECT_ROOT,
        "evaluation",
        "independent_3d_test_metrics.json",
    ),
)
if (
    os.path.exists(OUTPUT_PATH)
    and not os.getenv("STREESHIELD_3D_METRICS")
):
    raise FileExistsError(
        f"Refusing to overwrite existing test metrics: {OUTPUT_PATH}"
    )


# ==================================================
# SETTINGS
# ==================================================

INPUT_SHAPE = (16, 128, 128, 3)

BATCH_SIZE = 2
THRESHOLD = 0.5


# ==================================================
# LOAD TEST DATA
# ==================================================

def load_test_data():

    test_path = os.path.join(
        DATASET_PATH,
        "test"
    )

    sequences = []
    labels = []
    filenames = []

    # REAL = 0
    # FAKE = 1

    class_mapping = {
        "real": 0,
        "fake": 1
    }

    for class_name, label in class_mapping.items():

        class_path = os.path.join(
            test_path,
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

                if not sequence_file.lower().endswith(
                    ".npy"
                ):
                    continue

                sequence_path = os.path.join(
                    video_path,
                    sequence_file
                )

                sequence = np.load(
                    sequence_path,
                    allow_pickle=False
                )

                # ------------------------------------------
                # VERIFY SHAPE
                # ------------------------------------------

                if sequence.shape != INPUT_SHAPE:

                    raise ValueError(
                        f"Invalid sequence shape:\n"
                        f"{sequence_path}\n"
                        f"Expected: {INPUT_SHAPE}\n"
                        f"Found: {sequence.shape}"
                    )

                sequences.append(
                    sequence.astype(np.float32)
                )

                labels.append(label)
                filenames.append(
                    os.path.join(
                        class_name,
                        video_name,
                        sequence_file,
                    )
                )

    X_test = np.asarray(
        sequences,
        dtype=np.float32
    )

    y_test = np.asarray(
        labels,
        dtype=np.int32
    )

    if not len(y_test):
        raise ValueError(
            f"No test sequences found under: {test_path}"
        )

    return X_test, y_test, filenames


# ==================================================
# LOAD TRAINED MODEL
# ==================================================

print("\n========================================")
print("       LOADING TRAINED 3D CNN")
print("========================================")

if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        f"Trained model not found:\n{MODEL_PATH}"
    )

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Model loaded successfully.")

print(
    "Model input shape :",
    model.input_shape
)

print(
    "Model output shape:",
    model.output_shape
)


# ==================================================
# LOAD TEST DATA
# ==================================================

X_test, y_test, test_filenames = load_test_data()

print("\n========================================")
print("          TEST DATASET")
print("========================================")

print(
    "Test shape :",
    X_test.shape
)

print(
    "Labels     :",
    y_test.shape
)

print(
    "REAL       :",
    np.sum(y_test == 0)
)

print(
    "FAKE       :",
    np.sum(y_test == 1)
)


# ==================================================
# EVALUATE MODEL
# ==================================================

print("\n========================================")
print("       TEST DATASET EVALUATION")
print("========================================")

test_loss, test_accuracy = model.evaluate(
    X_test,
    y_test,
    batch_size=BATCH_SIZE,
    verbose=1
)


# ==================================================
# GENERATE PREDICTIONS
# ==================================================

probabilities = model.predict(
    X_test,
    batch_size=BATCH_SIZE,
    verbose=1
).flatten()


# Convert probability to class
# >= 0.5 = FAKE
# < 0.5  = REAL

predicted_labels = (
    probabilities >= THRESHOLD
).astype(np.int32)


# ==================================================
# CALCULATE METRICS
# ==================================================

sequence_metrics = calculate_binary_metrics(
    y_test,
    predicted_labels,
    probabilities,
)

accuracy = sequence_metrics["accuracy"]
precision = sequence_metrics["precision"]
recall = sequence_metrics["recall"]
f1 = sequence_metrics["f1_score"]
roc_auc = sequence_metrics["roc_auc"]
matrix = sequence_metrics["confusion_matrix"]


# ==================================================
# DISPLAY RESULTS
# ==================================================

print("\n========================================")
print("          3D CNN TEST RESULTS")
print("========================================")

print(
    f"Test loss     : {test_loss:.4f}"
)

print(
    f"Test accuracy : {test_accuracy:.4f} "
    f"({test_accuracy * 100:.2f}%)"
)

print(
    f"Accuracy      : {accuracy:.4f} "
    f"({accuracy * 100:.2f}%)"
)

print(
    f"Precision     : {precision:.4f} "
    f"({precision * 100:.2f}%)"
)

print(
    f"Recall        : {recall:.4f} "
    f"({recall * 100:.2f}%)"
)

print(
    f"F1-score      : {f1:.4f} "
    f"({f1 * 100:.2f}%)"
)

print(
    "ROC-AUC       :",
    (
        f"{roc_auc:.4f}"
        if roc_auc is not None
        else sequence_metrics["roc_auc_status"]
    ),
)

print(
    "PR-AUC (AP)   :",
    (
        f"{sequence_metrics['pr_auc']:.4f}"
        if sequence_metrics["pr_auc"] is not None
        else sequence_metrics["pr_auc_status"]
    ),
)

print(
    f"Confusion matrix:\n{matrix}"
)

print("========================================")


# Aggregate repeated sequences from the same test video.
video_probabilities = {}
video_labels = {}

for filename, actual, probability in zip(
    test_filenames,
    y_test,
    probabilities,
):
    parts = filename.replace("\\", "/").split("/")
    video_key = "/".join(parts[:2])
    video_probabilities.setdefault(video_key, []).append(float(probability))
    video_labels[video_key] = int(actual)

video_actual = []
video_predicted = []
video_scores = []

for video_key in sorted(video_probabilities):
    mean_probability = float(
        np.mean(video_probabilities[video_key])
    )
    video_actual.append(video_labels[video_key])
    video_predicted.append(
        int(mean_probability >= THRESHOLD)
    )
    video_scores.append(mean_probability)

video_metrics = calculate_binary_metrics(
    video_actual,
    video_predicted,
    video_scores,
)

video_metrics["test_videos"] = len(video_actual)
video_metrics["aggregation_unit"] = (
    "class/video folder; source-pair dependence is not removed"
)
video_metrics["video_probabilities"] = {
    key: {
        "mean_probability": float(np.mean(values)),
        "sequence_count": len(values),
        "label": int(video_labels[key]),
    }
    for key, values in sorted(video_probabilities.items())
}

metrics = {
    "model_path": MODEL_PATH,
    "dataset_path": DATASET_PATH,
    "test_sequences": int(len(y_test)),
    "class_counts": {
        "real": int(np.sum(y_test == 0)),
        "fake": int(np.sum(y_test == 1)),
    },
    "sequence_level": {
        "test_loss": float(test_loss),
        **sequence_metrics,
        "probability_min": float(probabilities.min()),
        "probability_max": float(probabilities.max()),
        "probability_mean": float(probabilities.mean()),
    },
    "video_level": video_metrics,
    "threshold": THRESHOLD,
    "threshold_selection": "fixed default; not tuned on the test set",
}

os.makedirs(
    os.path.dirname(OUTPUT_PATH),
    exist_ok=True,
)

with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8",
) as file:
    json.dump(metrics, file, indent=4)

print(
    "\nTest videos:",
    video_metrics["test_videos"],
)
print(
    "Video-level accuracy:",
    f"{video_metrics['accuracy']:.4f}",
)
print(
    "Video-level macro F1:",
    f"{video_metrics['macro_average']['f1_score']:.4f}",
)
print(
    "Metrics saved to:",
    OUTPUT_PATH,
)