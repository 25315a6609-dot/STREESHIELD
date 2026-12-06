import os

import numpy as np
import pandas as pd

if __package__:
    from .binary_metrics import calculate_binary_metrics
else:
    from binary_metrics import calculate_binary_metrics


# ==================================================
# PATHS
# ==================================================

EVALUATION_DIR = os.path.dirname(os.path.abspath(__file__))
BASIC_CNN_PREDICTIONS = os.getenv(
    "STREESHIELD_IMAGE_PREDICTIONS",
    os.path.join(EVALUATION_DIR, "test_predictions.csv"),
)
CNN3D_PREDICTIONS = os.getenv(
    "STREESHIELD_3D_PREDICTIONS",
    os.path.join(EVALUATION_DIR, "test_3d_predictions.csv"),
)


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def find_column(df, candidates):
    """
    Find a column using several possible names.
    """

    lower_map = {
        column.lower().strip(): column
        for column in df.columns
    }

    for candidate in candidates:

        key = candidate.lower().strip()

        if key in lower_map:
            return lower_map[key]

    return None


def convert_label(value):
    """
    Convert REAL/FAKE or 0/1 to numeric labels.

    REAL = 0
    FAKE = 1
    """

    if isinstance(value, str):

        value = value.strip().upper()

        if value == "REAL":
            return 0

        if value == "FAKE":
            return 1

    try:
        numeric_value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid binary label: {value!r}") from error

    if not np.isfinite(numeric_value) or numeric_value not in (0.0, 1.0):
        raise ValueError(f"Invalid binary label: {value!r}")

    return int(numeric_value)


def load_prediction_file(path, model_name):

    print("\n========================================")
    print(f"      LOADING {model_name}")
    print("========================================")

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"Prediction file not found:\n{path}"
        )

    df = pd.read_csv(path)

    print("File:", path)
    print("Rows:", len(df))
    print("Columns:", list(df.columns))

    # ------------------------------------------------
    # FIND ACTUAL LABEL COLUMN
    # ------------------------------------------------

    actual_column = find_column(
        df,
        [
            "actual_label",
            "actual",
            "true_label",
            "true",
            "label",
            "y_true"
        ]
    )

    # ------------------------------------------------
    # FIND PREDICTED LABEL COLUMN
    # ------------------------------------------------

    predicted_column = find_column(
        df,
        [
            "predicted_label",
            "prediction",
            "predicted",
            "y_pred"
        ]
    )

    # ------------------------------------------------
    # FIND PROBABILITY / SCORE COLUMN
    # ------------------------------------------------

    probability_column = find_column(
        df,
        [
            "predicted_probability",
            "probability",
            "prob",
            "score",
            "confidence",
            "prediction_probability",
            "y_score"
        ]
    )

    if actual_column is None:
        raise ValueError(
            f"Could not find actual-label column in {path}\n"
            f"Available columns: {list(df.columns)}"
        )

    if predicted_column is None:
        raise ValueError(
            f"Could not find predicted-label column in {path}\n"
            f"Available columns: {list(df.columns)}"
        )

    if probability_column is None:
        raise ValueError(
            f"Could not find probability/score column in {path}\n"
            f"ROC-AUC and PR-AUC require a probability or prediction score.\n"
            f"Available columns: {list(df.columns)}"
        )

    print("\nDetected columns:")
    print("Actual label :", actual_column)
    print("Predicted    :", predicted_column)
    print("Probability  :", probability_column)

    # ------------------------------------------------
    # CONVERT LABELS
    # ------------------------------------------------

    y_true = df[actual_column].apply(
        convert_label
    ).to_numpy()

    y_pred = df[predicted_column].apply(
        convert_label
    ).to_numpy()

    y_score = pd.to_numeric(
        df[probability_column],
        errors="coerce"
    ).to_numpy()

    if pd.isna(y_score).any():

        raise ValueError(
            f"Invalid probability values found in {path}"
        )

    return y_true, y_pred, y_score


# ==================================================
# CALCULATE METRICS
# ==================================================

def calculate_metrics(
    y_true,
    y_pred,
    y_score
):
    metrics = calculate_binary_metrics(y_true, y_pred, y_score)
    return {
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1_score"],
        "roc_auc": metrics["roc_auc"],
        "roc_auc_status": metrics["roc_auc_status"],
        "pr_auc": metrics["pr_auc"],
        "pr_auc_status": metrics["pr_auc_status"],
    }


def format_metric(value):
    if value is None:
        return "undefined"
    return f"{value:.4f} ({value * 100:.2f}%)"


def main():
    basic_true, basic_pred, basic_score = load_prediction_file(
        BASIC_CNN_PREDICTIONS,
        "BASIC CNN",
    )
    cnn3d_true, cnn3d_pred, cnn3d_score = load_prediction_file(
        CNN3D_PREDICTIONS,
        "3D CNN",
    )

    print("\n========================================")
    print("          DATASET CHECK")
    print("========================================")
    for model_name, y_true, y_pred in (
        ("BASIC CNN", basic_true, basic_pred),
        ("3D CNN", cnn3d_true, cnn3d_pred),
    ):
        print(f"\n{model_name}")
        print("REAL actual:", int(np.sum(y_true == 0)))
        print("FAKE actual:", int(np.sum(y_true == 1)))
        print("REAL predicted:", int(np.sum(y_pred == 0)))
        print("FAKE predicted:", int(np.sum(y_pred == 1)))

    results = (
        ("BASIC CNN", calculate_metrics(basic_true, basic_pred, basic_score)),
        ("3D CNN", calculate_metrics(cnn3d_true, cnn3d_pred, cnn3d_score)),
    )
    print("\n========================================")
    print("       PHASE 8B — MODEL EVALUATION")
    print("========================================")
    for model_name, metrics in results:
        print(f"\n{model_name}")
        for label, key in (
            ("Accuracy", "accuracy"),
            ("Precision", "precision"),
            ("Recall", "recall"),
            ("F1-score", "f1"),
            ("ROC-AUC", "roc_auc"),
            ("PR-AUC", "pr_auc"),
        ):
            print(f"{label:10}: {format_metric(metrics[key])}")
        if metrics["roc_auc"] is None:
            print("ROC-AUC status:", metrics["roc_auc_status"])
        if metrics["pr_auc"] is None:
            print("PR-AUC status:", metrics["pr_auc_status"])

    print("\n========================================")
    print("       PHASE 8B COMPLETED")
    print("========================================")


if __name__ == "__main__":
    main()