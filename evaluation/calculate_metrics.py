import os
import pandas as pd

from binary_metrics import calculate_binary_metrics


# --------------------------------------------------
# PATH
# --------------------------------------------------

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREDICTIONS_PATH = os.getenv(
    "STREESHIELD_IMAGE_PREDICTIONS",
    os.path.join(PROJECT_ROOT, "evaluation", "test_predictions.csv"),
)


# --------------------------------------------------
# LOAD PREDICTIONS
# --------------------------------------------------

data = pd.read_csv(PREDICTIONS_PATH)

print("Historical prediction file loaded successfully.")
print("Historical test samples:", len(data))
print(
    "Validity: image test metrics are exploratory because confirmed "
    "near-duplicates crossed the training/test split."
)


# --------------------------------------------------
# CONVERT LABELS TO NUMBERS
# --------------------------------------------------

y_true = data["actual_label"].str.upper().map({
    "REAL": 0,
    "FAKE": 1
})

y_pred = data["predicted_label"].str.upper().map({
    "REAL": 0,
    "FAKE": 1
})

y_probability = pd.to_numeric(
    data["predicted_probability"],
    errors="coerce",
)


# --------------------------------------------------
# CALCULATE METRICS
# --------------------------------------------------

metrics = calculate_binary_metrics(
    y_true,
    y_pred,
    y_probability,
)


# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\n========================================")
print("  HISTORICAL EXPLORATORY METRICS")
print("========================================")

print(f"Accuracy  : {metrics['accuracy']:.4f}")
print(f"Fake precision: {metrics['precision']:.4f}")
print(f"Fake recall   : {metrics['recall']:.4f}")
print(f"Fake F1-score : {metrics['f1_score']:.4f}")
print(f"Macro F1-score: {metrics['macro_average']['f1_score']:.4f}")
print(
    "ROC-AUC       :",
    (
        f"{metrics['roc_auc']:.4f}"
        if metrics["roc_auc"] is not None
        else metrics["roc_auc_status"]
    ),
)
print(
    "PR-AUC (AP)   :",
    (
        f"{metrics['pr_auc']:.4f}"
        if metrics["pr_auc"] is not None
        else metrics["pr_auc_status"]
    ),
)
print("Confusion matrix [REAL, FAKE]:")
print(metrics["confusion_matrix"])
print("Class-wise metrics:")
for class_name, class_metrics in metrics["per_class"].items():
    print(
        f"  {class_name.upper():4s} "
        f"precision={class_metrics['precision']:.4f} "
        f"recall={class_metrics['recall']:.4f} "
        f"f1={class_metrics['f1_score']:.4f} "
        f"support={class_metrics['support']}"
    )

print("========================================")