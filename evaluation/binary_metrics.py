import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


CLASS_NAMES = ("real", "fake")


def calculate_binary_metrics(y_true, y_predicted, y_scores):
    y_true = np.asarray(y_true)
    y_predicted = np.asarray(y_predicted)
    y_scores = np.asarray(y_scores, dtype=np.float64)

    if y_true.ndim != 1 or y_predicted.ndim != 1 or y_scores.ndim != 1:
        raise ValueError("Binary metric inputs must be one-dimensional.")
    if not len(y_true):
        raise ValueError("Cannot calculate metrics for an empty evaluation set.")
    if len(y_true) != len(y_predicted) or len(y_true) != len(y_scores):
        raise ValueError("Labels, predictions, and scores must have equal lengths.")
    if not np.isin(y_true, (0, 1)).all():
        raise ValueError("True labels must use REAL=0 and FAKE=1.")
    if not np.isin(y_predicted, (0, 1)).all():
        raise ValueError("Predicted labels must use REAL=0 and FAKE=1.")
    if not np.isfinite(y_scores).all() or ((y_scores < 0) | (y_scores > 1)).any():
        raise ValueError("Prediction scores must be finite values between 0 and 1.")

    precision, recall, f1_score, support = precision_recall_fscore_support(
        y_true,
        y_predicted,
        labels=(0, 1),
        zero_division=0,
    )
    class_metrics = {
        class_name: {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1_score": float(f1_score[index]),
            "support": int(support[index]),
        }
        for index, class_name in enumerate(CLASS_NAMES)
    }

    class_counts = {
        class_name: int(np.sum(y_true == index))
        for index, class_name in enumerate(CLASS_NAMES)
    }
    macro_average = {
        metric_name: float(np.mean([
            class_metrics[class_name][metric_name]
            for class_name in CLASS_NAMES
        ]))
        for metric_name in ("precision", "recall", "f1_score")
    }
    total_support = len(y_true)
    weighted_average = {
        metric_name: float(sum(
            class_metrics[class_name][metric_name]
            * class_metrics[class_name]["support"]
            for class_name in CLASS_NAMES
        ) / total_support)
        for metric_name in ("precision", "recall", "f1_score")
    }

    has_both_classes = len(np.unique(y_true)) == 2
    roc_auc = (
        float(roc_auc_score(y_true, y_scores))
        if has_both_classes
        else None
    )
    pr_auc = (
        float(average_precision_score(y_true, y_scores))
        if has_both_classes
        else None
    )
    top_label_confidence = np.where(
        y_predicted == 1,
        y_scores,
        1.0 - y_scores,
    )
    correct = (y_true == y_predicted).astype(np.float64)
    bin_indices = np.minimum(
        (top_label_confidence * 10).astype(np.int64),
        9,
    )
    calibration_bins = []
    for bin_index in range(10):
        in_bin = bin_indices == bin_index
        if not np.any(in_bin):
            continue
        calibration_bins.append({
            "lower_bound": bin_index / 10,
            "upper_bound": (bin_index + 1) / 10,
            "count": int(np.sum(in_bin)),
            "mean_confidence": float(np.mean(top_label_confidence[in_bin])),
            "accuracy": float(np.mean(correct[in_bin])),
        })
    expected_calibration_error = float(sum(
        item["count"] / total_support
        * abs(item["accuracy"] - item["mean_confidence"])
        for item in calibration_bins
    ))

    return {
        "sample_count": int(total_support),
        "class_counts": class_counts,
        "accuracy": float(np.mean(y_true == y_predicted)),
        "precision": class_metrics["fake"]["precision"],
        "recall": class_metrics["fake"]["recall"],
        "f1_score": class_metrics["fake"]["f1_score"],
        "roc_auc": roc_auc,
        "roc_auc_status": (
            "defined"
            if has_both_classes
            else "undefined: evaluation set contains only one class"
        ),
        "pr_auc": pr_auc,
        "pr_auc_method": "average_precision",
        "pr_auc_status": (
            "defined"
            if has_both_classes
            else "undefined: evaluation set contains only one class"
        ),
        "brier_score": float(np.mean((y_scores - y_true) ** 2)),
        "expected_calibration_error": expected_calibration_error,
        "calibration_bins": calibration_bins,
        "confusion_matrix": confusion_matrix(
            y_true,
            y_predicted,
            labels=(0, 1),
        ).tolist(),
        "per_class": class_metrics,
        "macro_average": macro_average,
        "weighted_average": weighted_average,
    }
