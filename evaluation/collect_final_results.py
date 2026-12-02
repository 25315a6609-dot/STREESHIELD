import csv
import json
import os

from binary_metrics import calculate_binary_metrics


# ==================================================
# PATHS
# ==================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def project_path(environment_name, default_path):
    return os.getenv(
        environment_name,
        os.path.join(PROJECT_ROOT, default_path),
    )


BASIC_HISTORY_PATH = project_path(
    "STREESHIELD_IMAGE_HISTORY",
    os.path.join("training", "training_history.json"),
)
CNN3D_HISTORY_PATH = project_path(
    "STREESHIELD_3D_HISTORY",
    os.path.join("training", "training_3d_history.json"),
)
OUTPUT_PATH = project_path(
    "STREESHIELD_PHASE10_RESULTS",
    os.path.join("evaluation", "phase10_final_results.json"),
)
BASIC_PREDICTIONS_PATH = project_path(
    "STREESHIELD_IMAGE_PREDICTIONS",
    os.path.join("evaluation", "test_predictions.csv"),
)
CNN3D_PREDICTIONS_PATH = project_path(
    "STREESHIELD_3D_PREDICTIONS",
    os.path.join("evaluation", "test_3d_predictions.csv"),
)
BASIC_MODEL_PATH = project_path(
    "STREESHIELD_IMAGE_OUTPUT_MODEL",
    os.path.join("models", "trained_basic_cnn.keras"),
)
CNN3D_MODEL_PATH = project_path(
    "STREESHIELD_3D_OUTPUT_MODEL",
    os.path.join("models", "trained_3d_cnn.keras"),
)

# ==================================================
# METRICS FROM SAVED PREDICTIONS
# ==================================================

def load_prediction_metrics(path):
    label_mapping = {"REAL": 0, "FAKE": 1}
    y_true = []
    y_predicted = []
    y_scores = []

    with open(path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required_columns = {
            "actual_label",
            "predicted_label",
            "predicted_probability",
        }
        missing_columns = required_columns.difference(reader.fieldnames or ())
        if missing_columns:
            raise ValueError(
                f"Prediction file {path} is missing columns: "
                f"{', '.join(sorted(missing_columns))}"
            )

        for row in reader:
            try:
                y_true.append(label_mapping[row["actual_label"].strip().upper()])
                y_predicted.append(
                    label_mapping[row["predicted_label"].strip().upper()]
                )
                y_scores.append(float(row["predicted_probability"]))
            except (KeyError, ValueError) as error:
                raise ValueError(
                    f"Invalid prediction row in {path}: {row}"
                ) from error

    return calculate_binary_metrics(y_true, y_predicted, y_scores)


basic_test = load_prediction_metrics(BASIC_PREDICTIONS_PATH)
cnn3d_test = load_prediction_metrics(CNN3D_PREDICTIONS_PATH)


# ==================================================
# LOAD TRAINING HISTORIES
# ==================================================

def load_history(path):

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Training history file not found:\n{path}"
        )

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


basic_history = load_history(
    BASIC_HISTORY_PATH
)

cnn3d_history = load_history(
    CNN3D_HISTORY_PATH
)


# ==================================================
# BUILD FINAL RESULT OBJECT
# ==================================================

results = {

    "project": "STREESHIELD",
    "evaluation_status": "historical_exploratory_not_independent",
    "validity_warning": (
        "These saved test predictions come from previously evaluated splits. "
        "Reviewed cross-split near-duplicates invalidate the image test as an "
        "independent estimate; video source independence is also unproven."
    ),

    "basic_cnn": {

        "evaluation_status": "exploratory_not_independent",
        "model_path": BASIC_MODEL_PATH,

        "test_predictions": BASIC_PREDICTIONS_PATH,

        "test_metrics":
            basic_test,

        "training_history":
            basic_history
    },

    "cnn_3d": {

        "evaluation_status": "historical_unreliable_small_test",
        "model_path": CNN3D_MODEL_PATH,

        "test_predictions": CNN3D_PREDICTIONS_PATH,

        "test_metrics":
            cnn3d_test,

        "training_history":
            cnn3d_history
    },

    "comparison_note": (
        "No independently validated winner is declared. The image metrics "
        "are contaminated by confirmed cross-split near-duplicates; the video "
        "model predicted all test sequences as FAKE on a small, source-uncertain "
        "test set."
    ),
}


# ==================================================
# SAVE
# ==================================================

with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        results,
        file,
        indent=4
    )


# ==================================================
# DISPLAY
# ==================================================

print("\n========================================")
print("       PHASE 10A — HISTORICAL RESULTS")
print("========================================")

print("\nBASIC CNN")

for metric in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"):
    value = basic_test[metric]
    formatted = f"{value:.4f}" if value is not None else "undefined"
    print(f"{metric:10s}: {formatted}")


print("\n3D CNN")

for metric in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"):
    value = cnn3d_test[metric]
    formatted = f"{value:.4f}" if value is not None else "undefined"
    print(f"{metric:10s}: {formatted}")


print("\nCOMPARISON:")
print(results["comparison_note"])


print("\nHistorical results saved to:")
print(OUTPUT_PATH)

print(
    "\nFile exists:",
    os.path.exists(OUTPUT_PATH)
)

print("\n========================================")
print("       PHASE 10A COMPLETED")
print("========================================")
