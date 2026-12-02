import pandas as pd
import os


# ==================================================
# OUTPUT
# ==================================================

OUTPUT_PATH = (
    r"E:\streesheild\evaluation\phase10_model_comparison.csv"
)


# ==================================================
# HISTORICAL EXPLORATORY METRICS
# ==================================================

data = {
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

comparison = pd.DataFrame(data)


# ==================================================
# FIND WINNER FOR EACH METRIC
# ==================================================

winners = []

for _, row in comparison.iterrows():

    if row["Basic CNN"] > row["3D CNN"]:

        winners.append(
            "Basic CNN"
        )

    elif row["3D CNN"] > row["Basic CNN"]:

        winners.append(
            "3D CNN"
        )

    else:

        winners.append(
            "Tie"
        )


comparison["Winner"] = winners
comparison["Historical metric leader"] = comparison["Winner"]
comparison["Winner"] = "Not established"
comparison["Validity"] = (
    "Historical only: image leakage confirmed; video test unreliable"
)


# ==================================================
# OVERALL
# ==================================================

basic_wins = winners.count(
    "Basic CNN"
)

cnn3d_wins = winners.count(
    "3D CNN"
)


if basic_wins > cnn3d_wins:

    overall_winner = "Basic CNN"

elif cnn3d_wins > basic_wins:

    overall_winner = "3D CNN"

else:

    overall_winner = "Tie"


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
print("      PHASE 10E — HISTORICAL MODEL METRICS")
print("========================================")

print("\n")
print(
    comparison.to_string(
        index=False
    )
)

print("\n========================================")
print("        VALIDITY STATUS")
print("========================================")

for _, row in comparison.iterrows():

    print(
        f"{row['Metric']:10s} -> "
        f"historical leader: {row['Historical metric leader']}; "
        "validated winner: not established"
    )


print("\nBasic CNN wins:", basic_wins)
print("3D CNN wins   :", cnn3d_wins)

print(
    "\nNo independent overall winner is established. "
    "The image test metrics are contaminated by confirmed cross-split "
    "duplicates, and the video model predicted all test sequences as FAKE."
)

print("\nComparison saved to:")
print(OUTPUT_PATH)

print(
    "\nFile exists:",
    os.path.exists(OUTPUT_PATH)
)

print("\n========================================")
print("       PHASE 10E COMPLETED")
print("========================================")