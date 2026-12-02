import pandas as pd
import os


# ==================================================
# OUTPUT
# ==================================================

OUTPUT_PATH = (
    r"E:\streesheild\evaluation\model_performance_comparison.csv"
)


# ==================================================
# HISTORICAL EXPLORATORY METRICS FROM PHASE 8B
# ==================================================

metrics = {
    "Metric": [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC"
    ],

    "Basic CNN": [
        0.6834,
        0.6609,
        0.7600,
        0.7070,
        0.7427
    ],

    "3D CNN": [
        0.5000,
        0.5000,
        1.0000,
        0.6667,
        0.4700
    ]
}


# ==================================================
# CREATE TABLE
# ==================================================

comparison = pd.DataFrame(
    metrics
)


# ==================================================
# BEST MODEL BY METRIC
# ==================================================

best_models = []

for _, row in comparison.iterrows():

    basic_value = row["Basic CNN"]
    cnn3d_value = row["3D CNN"]

    if basic_value > cnn3d_value:

        best = "Basic CNN"

    elif cnn3d_value > basic_value:

        best = "3D CNN"

    else:

        best = "Tie"

    best_models.append(best)


comparison["Best Model"] = best_models
comparison["Historical metric leader"] = comparison["Best Model"]
comparison["Best Model"] = "Not established"
comparison["Validity"] = (
    "Historical only: image leakage confirmed; video test unreliable"
)


# ==================================================
# SAVE
# ==================================================

comparison.to_csv(
    OUTPUT_PATH,
    index=False
)


# ==================================================
# DISPLAY
# ==================================================

print("\n========================================")
print("       PHASE 8E — HISTORICAL PERFORMANCE")
print("========================================")

print("\nPerformance comparison:\n")

print(
    comparison.to_string(
        index=False,
        formatters={
            "Basic CNN": "{:.4f}".format,
            "3D CNN": "{:.4f}".format
        }
    )
)


print("\n========================================")
print("        VALIDITY STATUS")
print("========================================")

for _, row in comparison.iterrows():

    print(
        f"{row['Metric']:10s} : "
        f"historical leader: {row['Historical metric leader']}; "
        "validated winner: not established"
    )


# ==================================================
# OVERALL OBSERVATION
# ==================================================

print("\nNo independent overall winner is established.")
print("The image test metrics are contaminated by confirmed cross-split duplicates.")
print("The video model predicted all test sequences as FAKE on a small test set.")


# ==================================================
# SAVE CHECK
# ==================================================

print("\nComparison table saved to:")
print(OUTPUT_PATH)

print(
    "\nFile exists:",
    os.path.exists(OUTPUT_PATH)
)

print("\n========================================")
print("       PHASE 8E COMPLETED")
print("========================================")