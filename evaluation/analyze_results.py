import os


# ==================================================
# HISTORICAL EXPLORATORY RESULTS
# ==================================================

basic = {
    "accuracy": 0.6834,
    "precision": 0.6609,
    "recall": 0.7600,
    "f1": 0.7070,
    "roc_auc": 0.7427
}

cnn3d = {
    "accuracy": 0.5000,
    "precision": 0.5000,
    "recall": 1.0000,
    "f1": 0.6667,
    "roc_auc": 0.4700
}


# ==================================================
# CONFUSION MATRIX RESULTS
# ==================================================

basic_cm = {
    "TN": None,
    "FP": None,
    "FN": None,
    "TP": None
}

cnn3d_cm = {
    "TN": 0,
    "FP": 10,
    "FN": 0,
    "TP": 10
}


# ==================================================
# COMPARE METRICS
# ==================================================

basic_wins = 0
cnn3d_wins = 0

for metric in basic:

    if basic[metric] > cnn3d[metric]:

        basic_wins += 1

    elif cnn3d[metric] > basic[metric]:

        cnn3d_wins += 1


# ==================================================
# DETERMINE OVERALL MODEL
# ==================================================

overall_winner = "None; independent validity has not been established"


# ==================================================
# DISPLAY ANALYSIS
# ==================================================

print("\n========================================")
print("       PHASE 8G — RESULTS ANALYSIS")
print("========================================")


# ==================================================
# BASIC CNN
# ==================================================

print("\n========== BASIC CNN ==========")

print(
    "Accuracy :",
    f"{basic['accuracy'] * 100:.2f}%"
)

print(
    "Precision:",
    f"{basic['precision'] * 100:.2f}%"
)

print(
    "Recall   :",
    f"{basic['recall'] * 100:.2f}%"
)

print(
    "F1-score :",
    f"{basic['f1'] * 100:.2f}%"
)

print(
    "ROC-AUC  :",
    f"{basic['roc_auc'] * 100:.2f}%"
)


# ==================================================
# 3D CNN
# ==================================================

print("\n========== 3D CNN ==========")

print(
    "Accuracy :",
    f"{cnn3d['accuracy'] * 100:.2f}%"
)

print(
    "Precision:",
    f"{cnn3d['precision'] * 100:.2f}%"
)

print(
    "Recall   :",
    f"{cnn3d['recall'] * 100:.2f}%"
)

print(
    "F1-score :",
    f"{cnn3d['f1'] * 100:.2f}%"
)

print(
    "ROC-AUC  :",
    f"{cnn3d['roc_auc'] * 100:.2f}%"
)


# ==================================================
# METRIC WINNERS
# ==================================================

print("\n========== HISTORICAL METRIC COMPARISON ==========")

metrics = [
    ("Accuracy", "accuracy"),
    ("Precision", "precision"),
    ("Recall", "recall"),
    ("F1-score", "f1"),
    ("ROC-AUC", "roc_auc")
]

for display_name, metric in metrics:

    if basic[metric] > cnn3d[metric]:

        winner = "Basic CNN"

    elif cnn3d[metric] > basic[metric]:

        winner = "3D CNN"

    else:

        winner = "Tie"

    print(f"{display_name:10s}: {winner} (historical only)")


# ==================================================
# OVERALL WINNER
# ==================================================

print("\n========== VALIDITY ==========")

print(
    "Basic CNN metric wins :",
    basic_wins
)

print(
    "3D CNN metric wins    :",
    cnn3d_wins
)

print(
    "Overall model winner:",
    overall_winner
)
print(
    "The image result is not independent because confirmed near-duplicates "
    "crossed train/validation/test."
)
print(
    "The 3D CNN predicted all 20 test sequences as FAKE on a small test set "
    "with unproven source independence."
)


# ==================================================
# FALSE PREDICTION ANALYSIS
# ==================================================

print("\n========== FALSE PREDICTION ANALYSIS ==========")

print("\nBasic CNN:")

print(
    "- The Basic CNN makes both REAL and FAKE predictions."
)

print(
    "- Its historical precision is 66.09%; the test split is not independent."
)

print(
    "- Its historical recall is 76.00%; this does not establish performance on independent data."
)

print(
    "- Its historical ROC-AUC is 74.27%; this does not establish independent ranking performance."
)


print("\n3D CNN:")

print(
    "- The 3D CNN predicts all 20 test sequences as FAKE."
)

print(
    "- Therefore it detects all 10 FAKE samples."
)

print(
    "- However, it also incorrectly labels all 10 REAL samples as FAKE."
)

print(
    "- This produces 100% recall but only 50% accuracy and 50% precision."
)

print(
    "- ROC-AUC of 47.00% indicates poor ranking/discrimination on this test set."
)


# ==================================================
# STRENGTHS
# ==================================================

print("\n========== STRENGTHS ==========")

print("\nBasic CNN strengths:")

print(
    "- It produced a higher historical score on the recorded image test; that test is not independent."
)

print(
    "- No reliable performance advantage has been established."
)

print(
    "- Requires only individual face/image input."
)

print(
    "- Simpler and computationally cheaper than a 3D CNN."
)


print("\n3D CNN strengths:")

print(
    "- Uses temporal information from multiple frames."
)

print(
    "- Can model spatial and temporal patterns jointly."
)

print(
    "- Its historical 100% recall reflects its all-FAKE predictions and is not evidence of reliability."
)


# ==================================================
# LIMITATIONS
# ==================================================

print("\n========== LIMITATIONS ==========")

print("\nBasic CNN limitations:")

print(
    "- Operates on individual images and does not explicitly model temporal information."
)

print(
    "- A single image can miss temporal inconsistencies that appear across frames."
)


print("\n3D CNN limitations:")

print(
    "- The current dataset contains only 80 training sequences."
)

print(
    "- The 3D CNN therefore has limited training diversity."
)

print(
    "- The model collapsed to predicting all test sequences as FAKE."
)

print(
    "- 3D CNN evaluation uses 20 video sequences, while the Basic CNN uses 398 image samples."
)

print(
    "- Its source independence is unproven, and it cannot be fairly compared with the contaminated image test."
)


# ==================================================
# WHY BASIC CNN PERFORMED BETTER
# ==================================================

print("\n========== INTERPRETATION ==========")

print(
    "The recorded image metrics are higher than some video metrics, but the "
    "image test is contaminated and the video test is small. No causal "
    "explanation or overall winner is established."
)

print(
    "The 3D CNN has the potential to capture temporal information, "
    "but the current video dataset is too small for reliable generalization."
)

print(
    "The current results should therefore be treated as a baseline comparison, "
    "not evidence that image-based CNNs are universally better than 3D CNNs."
)


# ==================================================
# SAVE TEXT ANALYSIS
# ==================================================

OUTPUT_PATH = (
    r"E:\streesheild\evaluation\phase8_analysis.txt"
)

analysis_text = f"""
PHASE 8G — HISTORICAL EXPLORATORY ANALYSIS

Overall validated winner: None
Validity: historical metrics only; image near-duplicate leakage confirmed;
video sample is small and source independence is unproven.

Basic CNN:
Accuracy: {basic['accuracy'] * 100:.2f}%
Precision: {basic['precision'] * 100:.2f}%
Recall: {basic['recall'] * 100:.2f}%
F1-score: {basic['f1'] * 100:.2f}%
ROC-AUC: {basic['roc_auc'] * 100:.2f}%

3D CNN:
Accuracy: {cnn3d['accuracy'] * 100:.2f}%
Precision: {cnn3d['precision'] * 100:.2f}%
Recall: {cnn3d['recall'] * 100:.2f}%
F1-score: {cnn3d['f1'] * 100:.2f}%
ROC-AUC: {cnn3d['roc_auc'] * 100:.2f}%

Basic CNN metric wins: {basic_wins}
3D CNN metric wins: {cnn3d_wins}

No independent model comparison is valid from these results. The historical
3D CNN evaluation predicted all test sequences as FAKE.
"""

with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        analysis_text.strip()
    )


# ==================================================
# FINAL STATUS
# ==================================================

print("\n========================================")
print("       PHASE 8G COMPLETED")
print("========================================")

print(
    "Analysis saved to:"
)

print(
    OUTPUT_PATH
)

print("========================================")