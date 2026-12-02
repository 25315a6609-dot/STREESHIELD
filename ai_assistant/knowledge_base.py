"""
STREESHIELD Phase 12D
Project Knowledge Base

Central knowledge source for the AI Assistant.
"""

STREESHIELD_KNOWLEDGE = """

# ==================================================
# STREESHIELD
# ==================================================

STREESHIELD is an AI-assisted deepfake detection
system that analyzes images and videos and provides
prediction, model score, AI analysis, rule-based flags,
reporting, and conversational assistance.


# ==================================================
# IMAGE DETECTION
# ==================================================

The image detection pipeline uses the Basic CNN.

Input:
128 x 128 RGB face image.

Processing:
1. Image is read using OpenCV.
2. A face is detected when a full-size image is uploaded.
3. The largest detected face is selected.
4. The face is resized to 128 x 128.
5. BGR is converted to RGB.
6. Pixel values are normalized to the 0-1 range.
7. The Basic CNN produces a probability.
8. Probability >= 0.5 is interpreted as FAKE.
9. Probability < 0.5 is interpreted as REAL.


# ==================================================
# BASIC CNN
# ==================================================

The Basic CNN performs image-level deepfake detection.

It learns image-level visual patterns from the training
dataset and classifies an input face as REAL or FAKE.

Historical legacy image results (not independent):

Accuracy: 68.34%
Precision: 66.09%
Recall: 76.00%
F1-score: 70.70%
Macro-F1: 68.14%
ROC-AUC: 74.27%

These legacy metrics came from a test split with reviewed cross-split
near-duplicates and are not an independent performance estimate.

Leakage-aware horizontal-flip candidate:

Validation (used for checkpoint selection):
Accuracy: 72.22%
Macro-F1: 72.20%
ROC-AUC: 79.22%

One controlled evaluation on the preserved 398-image test split:
Accuracy: 68.09%
Macro-F1: 68.05%
ROC-AUC: 75.98%
Brier score: 0.2082
Top-label expected calibration error: 0.0952

The test split has prior historical use and source/identity independence is
unproven. This result is exploratory, not independent; the candidate is not
promoted and the active application continues to load its configured trained
model artifacts. Calibration figures are descriptive only; no calibration or
threshold fitting was performed.


# ==================================================
# VIDEO DETECTION
# ==================================================

The video detection pipeline uses the 3D CNN.

The system extracts face frames from an uploaded video.

The final model input contains:

16 frames
128 x 128 pixels
3 RGB channels

Expected model input shape:

(16, 128, 128, 3)

Training and inference must use the same interval-20 sampling and
face-crop/normalization implementation. Videos without 16 usable sampled
face frames are rejected rather than densely sampled into a distribution
different from the training sequences.


# ==================================================
# 3D CNN
# ==================================================

The 3D CNN performs video-based deepfake detection.

Unlike a normal 2D CNN, the 3D CNN processes spatial and
temporal information.

Spatial information:
What the face looks like.

Temporal information:
How the face changes across frames.

Historical test results:

Accuracy: 50.00%
Precision: 50.00%
Recall: 100.00%
F1-score: 66.67%
ROC-AUC: 47.00%

Important limitation:

The current 3D CNN predicted every one of the 20 test sequences as FAKE.
Source-level independence is unproven and the sample is too small for a
reliability claim.

Therefore, its 100% recall should not be interpreted as
evidence that it is better overall than the Basic CNN.


# ==================================================
# OPENCV
# ==================================================

OpenCV is used for:

- Image loading
- Video loading
- Face detection
- Frame extraction
- Face cropping
- Image resizing
- BGR to RGB conversion
- Video preprocessing


# ==================================================
# PREPROCESSING
# ==================================================

Image preprocessing:

- Detect face
- Select largest face
- Crop face
- Resize to 128 x 128
- Convert BGR to RGB
- Normalize pixels by dividing by 255

Video preprocessing:

- Read video frames
- Detect faces
- Extract usable face frames
- Build a 16-frame sequence
- Resize each face to 128 x 128
- Normalize pixel values


# ==================================================
# STREAMLIT APPLICATION
# ==================================================

Streamlit provides the STREESHIELD user interface.

The application supports:

- Image Detection
- Video Detection
- AI Analysis
- Risk Assessment
- AI Assistant
- AI Reports
- About / project information

The interface also supports theme-aware presentation
for light and dark modes.


# ==================================================
# AI ANALYSIS
# ==================================================

The AI Analysis layer receives an existing model result.

It uses:

- Model name
- Prediction
- Uncalibrated model score
- Media type
- Raw model probability
- Media information

The analysis layer generates:

- Prediction explanation
- Score calibration note
- Possible manipulation indicators

Important:

Possible indicators are general model-oriented
interpretations. They do not prove that a specific
artifact exists in the uploaded media.


# ==================================================
# MODEL SCORE
# ==================================================

The displayed score is the maximum sigmoid output for the predicted class.
It is uncalibrated and is not the probability that a prediction is correct.
A score near 50% is close to the model's 0.5 class-decision boundary; it is
not a calibrated measure of uncertainty.


# ==================================================
# RISK ASSESSMENT
# ==================================================

STREESHIELD includes a risk-assessment layer that
applies fixed rules to the predicted class and uncalibrated model score.

Possible levels:

LOW
MEDIUM
HIGH

The LOW / MEDIUM / HIGH label is not a calibrated estimate of deepfake
likelihood or validated forensic risk, and is not proof of authenticity or
manipulation.


# ==================================================
# AI ASSISTANT
# ==================================================

The STREESHIELD AI Assistant can answer questions about:

- Deepfake detection
- Basic CNN
- 3D CNN
- OpenCV
- Image preprocessing
- Video preprocessing
- Uncalibrated model scores
- Risk assessment
- AI analysis
- Streamlit
- STREESHIELD methodology
- Model limitations
- Current experimental results


# ==================================================
# DETECTION QUESTIONS
# ==================================================

Examples of questions the assistant can answer:

Why was this image classified as REAL?

Why was this image classified as FAKE?

What does the model score mean?

How does the Basic CNN work?

How does the 3D CNN work?

Why does the 3D CNN use 16 frames?

What does OpenCV do?

How does STREESHIELD detect deepfakes?

Which model is better?

What are the limitations of the current system?


# ==================================================
# PROJECT COMPARISON
# ==================================================

Leakage-aware horizontal-flip image candidate (not promoted; exploratory):

Validation accuracy: 72.22%
Validation macro-F1: 72.20%
Validation ROC-AUC: 79.22%
Preserved-test accuracy: 68.09%
Preserved-test macro-F1: 68.05%
Preserved-test ROC-AUC: 75.98%

3D CNN (unreliable; all 20 test sequences predicted FAKE):

Accuracy: 50.00%
Precision: 50.00%
Recall: 100.00%
F1-score: 66.67%
Macro-F1: 33.33%
ROC-AUC: 47.00%

The image test split has prior historical use and source/identity independence
is unproven. The video test is small with unproven source independence. These
results do not establish an overall model winner or independent model quality.
The leakage-aware candidate remains frozen but not promoted; the application
loads its separately configured trained artifacts.


# ==================================================
# ERROR ANALYSIS
# ==================================================

Leakage-aware candidate confusion matrix from the single preserved-test run
(exploratory; not independent):

TN = 143
FP = 55
FN = 72
TP = 128

Basic CNN may produce false positives when REAL images
contain unusual lighting, blur, compression artifacts,
or patterns that differ from the training distribution.

False negatives may occur when manipulated images are
high quality or contain subtle artifacts.


3D CNN confusion matrix:

TN = 0
FP = 10
FN = 0
TP = 10

This reflects the model's tendency to classify every test
sequence as FAKE.


# ==================================================
# LIMITATIONS
# ==================================================

The current project has several limitations.

1. The video dataset is small compared with the scale
   needed for robust video deepfake detection.

2. The 3D CNN shows strong bias toward the FAKE class.

3. Model scores are not calibrated probabilities of correctness.

4. A single model prediction cannot prove that a specific
   forensic artifact exists.

5. Real-world media can differ substantially from the
   training distribution.


# ==================================================
# FUTURE SCOPE
# ==================================================

Possible improvements include:

- Larger video datasets
- Greater dataset diversity
- Transfer learning
- Improved temporal architectures
- Transformer-based video models
- Explainable AI visualizations
- Score calibration
- More extensive real-world testing
- Cloud deployment
- Advanced forensic report generation


# ==================================================
# PROJECT WORKFLOW
# ==================================================

Dataset
    ↓
Preprocessing
    ↓
Image CNN / Video 3D CNN
    ↓
REAL / FAKE + Uncalibrated model score
    ↓
AI Analysis
    ↓
Risk Assessment
    ↓
AI Report
    ↓
AI Assistant
    ↓
Streamlit Application
"""


def get_knowledge():
    """
    Return the complete STREESHIELD knowledge base.
    """

    return STREESHIELD_KNOWLEDGE


if __name__ == "__main__":

    knowledge = get_knowledge()

    print("\n========================================")
    print("       STREESHIELD KNOWLEDGE BASE")
    print("========================================")

    print(
        "Knowledge characters:",
        len(knowledge)
    )

    print(
        "Knowledge loaded:",
        bool(knowledge.strip())
    )

    print("\n========================================")
    print("          12D TEST COMPLETE")
    print("========================================")