# STREESHIELD

STREESHIELD is an AI-assisted deepfake detection project that provides:

- 128x128 image analysis with a Basic CNN
- 16-frame video analysis with a 3D CNN
- Rule-based AI analysis and risk interpretation
- An optional OpenAI assistant
- A Streamlit interface
- Evaluation reports and CSV results

This project is a portfolio prototype, not a forensic certification system.
The displayed top-class model score is uncalibrated, and the rule-based
indicator is not validated forensic evidence.

## Implementation status

- Streamlit image analysis uses explicit **Analyze image** action; processing is
  not started automatically after upload.
- Streamlit video analysis uses an explicit **Validate and analyze video**
  action.
- The active image CNN includes validated Grad-CAM model-attribution output
  when TensorFlow can compute gradients. Grad-CAM is presented as
  visualization only, never as proof of manipulation.
- The optional OpenAI assistant returns grounded offline answers when the API
  key or service is unavailable.
- Historical splits, model artifacts, and reports remain unchanged.
- A source-disjoint inventory can be generated with
  [`build_source_disjoint_manifest.py`](preprocessing/build_source_disjoint_manifest.py).
  It does not claim full source independence because person/capture provenance
  is unavailable.

## Architecture

```text
Upload
  |
  +-- Image -> OpenCV face crop -> RGB 128x128 /255 -> Basic CNN
  |
  +-- Video -> OpenCV frame sampling -> Haar face detection
             -> 16 RGB frames 128x128 /255 -> 3D CNN

Prediction -> rule-based risk -> explanation/report -> optional OpenAI assistant
```

## Evaluation status

There is currently **no independently validated image result or model
winner**. The previously reported image test metrics are historical and
exploratory: the candidate was trained on `processed_corrected`, which handled
only two known train/validation groups, while later review confirmed
additional train/validation and train/test near-duplicate groups. Its metrics
do not establish reliable improvement.

The historical reports recorded:

| Metric | Basic CNN | 3D CNN |
|---|---:|---:|
| Test samples | 398 images | 20 sequences |
| Accuracy | 68.34% | 50.00% |
| Precision | 66.09% | 50.00% |
| Recall | 76.00% | 100.00% |
| F1-score | 70.70% | 66.67% |
| Macro F1-score | 68.14% | 33.33% |
| ROC-AUC | 74.27% | 47.00% |

These image metrics are not independent. Precision, recall, and F1-score refer
to the FAKE class at the fixed 0.5 threshold; macro F1 averages REAL and FAKE.
The image and video tests also differ in modality, unit, size, and source
independence, so they do not establish a direct model winner.
New outputs from the shared binary evaluator also report PR-AUC as
scikit-learn average precision for the FAKE class; it is marked undefined for
single-class evaluation sets. Existing historical and one-time evaluation
reports are not regenerated. The legacy CSV comparison uses the same shared
metric implementation, retains its existing metric keys, and now displays
PR-AUC and an explicit undefined status where applicable.

A new leakage-aware horizontal-flip candidate was frozen after validation and
evaluated exactly once on the preserved 398-image test membership. The test
split has prior historical use and source/identity independence is unproven,
so this result is exploratory, not independent:

| Metric | Result |
|---|---:|
| Accuracy | 68.09% |
| Macro F1-score | 68.05% |
| ROC-AUC | 0.7598 |
| Brier score | 0.2082 |
| Top-label expected calibration error | 0.0952 |

At the fixed 0.5 threshold, REAL recall was 72.22% and FAKE recall was 64.00%.
At the selected epoch, training accuracy was 81.08% versus validation accuracy
of 72.22%, a descriptive 8.86-point gap. Calibration results are descriptive;
no thresholds or calibration parameters were fitted. Do not tune, promote, or
claim independent performance from this one-time result. The guarded report is
[`image_candidate_preserved_test_once.json`](evaluation/image_candidate_preserved_test_once.json).
Validation-only calibration diagnostics are in
[`image_candidate_validation_calibration.json`](evaluation/image_candidate_validation_calibration.json):
Brier score 0.1901 and top-label expected calibration error 0.0565. Validation
was used for checkpoint selection, so these diagnostics are not independent.

The 3D CNN is a weak baseline: it predicts every current test sequence as
FAKE and has probabilities in the narrow range `0.5007-0.5014`. It should not
be described as a reliable detector.

See [the 3D CNN root-cause analysis](documentation/3D_CNN_ROOT_CAUSE.md) and
[the machine-readable 3D metrics](evaluation/3d_cnn_test_metrics.json). The
image candidate's historical measurements are annotated as non-independent
in [the image metrics report](evaluation/image_cnn_test_metrics.json). Two
leakage-aware image candidates have now been trained and assessed on validation
and the horizontal-flip candidate has had one exploratory preserved-test run.
Neither candidate was promoted; the original active app artifact remains in
use.

### Leakage-aware image candidate comparison

After explicit approval, two scratch runs used the leakage-aware train/valid
copy with seed 42, deterministic operations, batch size 32, and a 30-epoch
limit. Only augmentation differed. The validation split has 396 images (196
REAL, 200 FAKE):

| Variant | Accuracy | Macro F1 | ROC-AUC | Selected epoch |
|---|---:|---:|---:|---:|
| No augmentation | 65.40% | 65.39% | 0.7215 | 7 |
| Horizontal flip | 72.22% | 72.20% | 0.7922 | 14 |

This is a validation improvement over the no-augmentation control, not an
independent performance result: validation was used for checkpoint selection.
The horizontal-flip candidate was then evaluated once on the preserved test
split under a fixed threshold. It remains unpromoted; the held-out result is
exploratory because source/identity independence is unknown and the split has
prior historical use.
Full metrics are recorded in the
[no-augmentation report](evaluation/image_baseline_validation.json) and the
[horizontal-flip report](evaluation/image_candidate_validation.json).
The active `models/trained_basic_cnn.keras` hash was
`7450fd7d2ab2e5e0641e39bb549c8e12257ea08b8cf20fc53153b3c1398cb91b` before
and after these runs, but the
[read-only audit manifest](evaluation/task10_readonly_audit/dataset_hash_manifest.json)
records `4c795da1d37f7c06d7741e1447b39f7e25a069732cbb7fdd3e568fb22f0384e0`.
Its provenance between those snapshots is unresolved; the new candidates were
saved separately.

## Setup

Create a virtual environment and install dependencies:

```powershell
py -3.11 -m venv venv
venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The project currently expects Windows external dataset paths by default:

- `D:\STREESHIELD_Dataset`
- `D:\STREESHIELD_VideoDataset`

The checked environment used Python 3.11.9, TensorFlow 2.21.0, NumPy 2.4.6,
OpenCV 4.13.0.92, and Streamlit 1.61.1. The OpenCV requirement now matches
the installed package metadata; a clean environment reinstall has not been
performed.

Training scripts accept environment-variable overrides:

```text
STREESHIELD_SEED
STREESHIELD_IMAGE_DATASET
STREESHIELD_RAW_DATASET
STREESHIELD_PROCESSED_DATASET
STREESHIELD_PREPROCESSING_REPORT
STREESHIELD_IMAGE_PROCESSED_DATASET
STREESHIELD_IMAGE_CORRECTED_SPLIT_OUTPUT
STREESHIELD_IMAGE_MODEL
STREESHIELD_IMAGE_OUTPUT_MODEL
STREESHIELD_IMAGE_CHECKPOINT
STREESHIELD_IMAGE_HISTORY
STREESHIELD_IMAGE_METADATA
STREESHIELD_IMAGE_EPOCHS
STREESHIELD_IMAGE_AUGMENTATION
STREESHIELD_DETERMINISTIC
STREESHIELD_VIDEO_SPLIT_DATASET
STREESHIELD_3D_MODEL
STREESHIELD_3D_OUTPUT_MODEL
STREESHIELD_3D_CHECKPOINT
STREESHIELD_3D_HISTORY
STREESHIELD_3D_METADATA
STREESHIELD_3D_EPOCHS
STREESHIELD_3D_METRICS
STREESHIELD_VIDEO_ORIGINAL_PATH
STREESHIELD_VIDEO_FRAMES_PATH
STREESHIELD_VIDEO_PROCESSED_FRAMES_PATH
STREESHIELD_VIDEO_SEQUENCE_DATASET
STREESHIELD_VIDEO_SPLIT_OUTPUT
STREESHIELD_IMAGE_PREDICTIONS
STREESHIELD_3D_PREDICTIONS
STREESHIELD_PHASE10_RESULTS
STREESHIELD_IMAGE_EVALUATION_DATASET
STREESHIELD_IMAGE_VALIDATION_METRICS
STREESHIELD_3D_EVALUATION_DATASET
STREESHIELD_BASIC_CNN_MODEL
STREESHIELD_CNN3D_MODEL
```

Video extraction, face processing, and sequence generation are import-safe and
can be run directly as scripts. Set the corresponding path variables above to
choose inputs and outputs. Each generation step refuses a nonempty output
directory, so use a new or empty destination rather than mixing stale outputs
with a new run. The 3D CNN training script also refuses to overwrite existing
model, checkpoint, history, or metadata artifacts. A future 3D training run
records a SHA-256 digest of its ordered train/validation float32 inputs, class
counts, seed, architecture settings, timestamps, duration, and runtime hardware
and software versions.

## Run the application

```powershell
venv\Scripts\python.exe -m streamlit run app/app.py
```

The app loads the exact files `models\trained_basic_cnn.keras` and
`models\trained_3d_cnn.keras`. Model archives are excluded from Git; supply
these trained files before starting the app. A missing artifact causes an
explicit initialization error rather than a display-only fallback. The two
`STREESHIELD_*_MODEL` variables above can point to alternate trained artifacts;
each loaded model must match the app's input/output shape contract.

To enable the optional OpenAI assistant, set an environment variable in the
current shell and restart the application:

```powershell
venv\Scripts\python.exe -m pip install -r requirements-ai.txt
$env:OPENAI_API_KEY = "your-key"
venv\Scripts\python.exe -m streamlit run app/app.py
```

The assistant is optional; the detection UI starts without the optional
package or an API key. Assistant questions and text detection metadata are
sent to OpenAI; uploaded images and videos are not. Never commit API keys or
`.env` files containing credentials.

## Train

The legacy image preprocessor now requires a new output directory and writes a
JSONL outcome for each image (`processed`, `no_face`, or `failed`). It defaults
to `train` and `valid` only; test images are included only with the explicit
`--include-test` option. It never defaults to overwriting the existing
`processed` tree:

```powershell
venv\Scripts\python.exe preprocessing/process_dataset.py `
  --source-root "D:\STREESHIELD_Dataset" `
  --output-root "D:\STREESHIELD_Dataset\processed_rebuilt"
```

The pipeline records outcomes for future runs. Historical preprocessing reasons
for the already-audited 29 raw files with no processed counterpart were not
persisted and cannot be reconstructed; see the lineage report under
`evaluation/task10_followup_investigation/`.

Create the leakage-aware image input once. This copies the existing processed
images to `D:\STREESHIELD_Dataset\processed_leakage_aware`, quarantines six
training-side near-duplicate candidates, keeps validation/test membership and
test bytes unchanged, and refuses to overwrite an existing output:

```powershell
venv\Scripts\python.exe preprocessing/build_corrected_image_split.py
```

Basic CNN:

```powershell
venv\Scripts\python.exe training/train_cnn.py
```

3D CNN:

```powershell
venv\Scripts\python.exe training/train_3d_cnn.py
```

The image script defaults to the leakage-aware dataset and, when no
`STREESHIELD_IMAGE_MODEL` warm-start path is supplied, starts from the
repository CNN architecture. It writes a separate candidate artifact and
records the dataset-manifest hash, seed, augmentation, selected epoch, package
versions, and runtime. It does not replace the active app model. Set
`STREESHIELD_IMAGE_AUGMENTATION=none` for a no-augmentation baseline or
`horizontal_flip` for the candidate run; use distinct output, history,
checkpoint, and metadata paths for each run. The completed runs wrote separate
candidate artifacts and validation reports; the training script now refuses
to overwrite existing output paths. Future training still requires explicit
approval and must use fresh output paths.

The completed controlled comparison used the environment settings below.
These output paths now exist and the training script refuses to overwrite
them. Further training requires explicit approval and fresh, unique output
paths:

```powershell
# Baseline
Remove-Item Env:STREESHIELD_IMAGE_MODEL -ErrorAction SilentlyContinue
$env:STREESHIELD_SEED = "42"
$env:STREESHIELD_IMAGE_EPOCHS = "30"
$env:STREESHIELD_DETERMINISTIC = "1"
$env:STREESHIELD_IMAGE_AUGMENTATION = "none"
$env:STREESHIELD_IMAGE_OUTPUT_MODEL = "models\basic_cnn_leakage_aware_baseline.keras"
$env:STREESHIELD_IMAGE_CHECKPOINT = "models\basic_cnn_leakage_aware_baseline_best.keras"
$env:STREESHIELD_IMAGE_HISTORY = "training\image_baseline_history.json"
$env:STREESHIELD_IMAGE_METADATA = "training\image_baseline_metadata.json"
venv\Scripts\python.exe training/train_cnn.py
$env:STREESHIELD_IMAGE_VALIDATION_METRICS = "evaluation\image_baseline_validation.json"
venv\Scripts\python.exe evaluation/evaluate_image_validation.py

# Candidate: same settings and seed; only augmentation changes
$env:STREESHIELD_IMAGE_AUGMENTATION = "horizontal_flip"
$env:STREESHIELD_IMAGE_OUTPUT_MODEL = "models\basic_cnn_leakage_aware_candidate.keras"
$env:STREESHIELD_IMAGE_CHECKPOINT = "models\basic_cnn_leakage_aware_candidate_best.keras"
$env:STREESHIELD_IMAGE_HISTORY = "training\training_history_leakage_aware_candidate.json"
$env:STREESHIELD_IMAGE_METADATA = "training\image_leakage_aware_candidate_metadata.json"
venv\Scripts\python.exe training/train_cnn.py
$env:STREESHIELD_IMAGE_VALIDATION_METRICS = "evaluation\image_candidate_validation.json"
venv\Scripts\python.exe evaluation/evaluate_image_validation.py
```

The evaluator reads only `valid/` and labels its output as validation-based
checkpoint-selection evidence, not independent final performance.

The 3D script writes an experimental candidate and
checkpoint; it does not overwrite the app's current weak video baseline. The
default candidate is `models\experimental_3d_cnn_candidate.keras`, with history
in `training\training_3d_candidate_history.json`. The current compact
candidate did not improve validation accuracy and was not evaluated on the
test set. Promote a 3D candidate only after validation shows
meaningful class separation and an adequately source-disjoint evaluation set
is available.

## Evaluate

The old prediction CSVs and reports are historical only. The preserved test
split has already been used for the single exploratory evaluation recorded
above; do not use it again for tuning, calibration, promotion, or another
performance claim. The image prediction script requires a fresh independent
test directory with `real/` and `fake/` subfolders:

```powershell
$env:STREESHIELD_IMAGE_EVALUATION_DATASET = "D:\STREESHIELD_IndependentTest"
venv\Scripts\python.exe evaluation/generate_predictions.py
```

The preserved-test candidate evaluation is complete and guarded by
`evaluation/image_candidate_preserved_test_once.json`. Do not run that evaluator again or use this test set for tuning,
calibration, model selection, or additional performance claims.

The 3D evaluation script likewise requires a new source-independent dataset
root containing `test/real` and `test/fake`:

```powershell
$env:STREESHIELD_3D_EVALUATION_DATASET = "D:\STREESHIELD_IndependentVideoTest"
venv\Scripts\python.exe evaluation/evaluate_3d_cnn.py
```

The 3D evaluator reports sequence-level results and aggregates them per
class/video folder. Its test set contains 20 sequences and 16 class/video
folders, but those folders reuse only four source-video pairs (including
reversed fake-pair names). The
effective independent test groups are therefore much fewer than 16. This is
too small for confident generalization claims. The evaluator reports
REAL/FAKE class-wise metrics and macro averages at both levels; the image
metric script reports the same breakdown from saved predictions. Existing
comparison scripts and reports are historical and must not be used to claim a
validated winner.

## Run tests

Run the maintained pytest suite:

```powershell
venv\Scripts\python.exe -m pytest -q
```

Run the repository core suite:

```powershell
venv\Scripts\python.exe -m unittest discover -s tests -p "test*.py" -t .
```

Run the OpenAI assistant regressions:

```powershell
venv\Scripts\python.exe -m unittest ai_assistant.test_openai_assistant
```

Regenerate the read-only dataset integrity report:

```powershell
venv\Scripts\python.exe preprocessing/audit_dataset_integrity.py
```

The report is written to
`evaluation/dataset_integrity_report.json`. It does not modify the external
datasets or generated splits.

Confirmed near-duplicate image groups are declared in
`preprocessing/dataset_source_manifest.json`. A non-destructive split plan can
be generated with:

```powershell
venv\Scripts\python.exe preprocessing/plan_image_split.py
```

Tests marked as mocks/simulations do not call OpenAI or require a large model
experiment. Real model and external-dataset tests must be run separately when
the corresponding data and environment are available.

## Dataset and methodology limitations

- Every uploaded image is face-detected and cropped regardless of dimensions.
  A 128x128 upload is not assumed to be already processed.
- Haar detection may miss faces or select the largest of multiple faces.

- Image exact duplicates and cross-split duplicate hashes were checked.
- Reviewed near-duplicate image groups caused the prior candidate's image
  metrics to be classified as non-independent. Training-side members are
  quarantined in the separate leakage-aware copy.
- Identity-level image checks are not established.
- Video splits attempt source-component grouping from video names.
- Filename provenance is not sufficient to prove identity-level separation.
- Video training and inference now share interval-20 frame selection, largest
  face cropping, and RGB/0-1 normalization. Inference rejects inputs without
  16 usable interval-sampled faces; it does not use a dense-sampling fallback.
- Video inference scans no more than 18,000 source frames per upload.
- The 3D test set is only 20 sequences.
- The saved 3D CNN has 17.1M parameters but only 80 training sequences.
- The Basic CNN test set is 398 processed images.
- Pretraining, label provenance, identities, and representative population are
  not fully machine-readable.
- The displayed model score is the maximum sigmoid output for the predicted
  class; it is not a calibrated probability of correctness.
- Risk flags are rule-based thresholds over class and score, not validated
  clinical or forensic risk.
- AI indicators describe possible model-oriented patterns, not detected artifacts.

## Project structure

```text
app/                 Streamlit application and video preprocessing
ai_assistant/        OpenAI assistant and chat interface
ai_analysis/         Rule-based analysis, reporting, and risk assessment
models/              Saved CNN and 3D CNN model artifacts
training/            Image and 3D training scripts
preprocessing/       Dataset and video preparation scripts
evaluation/          Metrics, plots, predictions, and reports
tests/               Assertion-based core and media workflow tests
documentation/       Technical methodology documents
```
