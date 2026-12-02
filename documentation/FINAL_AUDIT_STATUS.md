# STREESHIELD final audit status

Date: 2026-12-02

This report consolidates the 12 work areas in the implementation brief. Prior
dataset lineage, duplicate review, video root-cause analysis, and app smoke
tests were reused rather than repeated. No raw image/video files or the
existing processed dataset were modified in this continuation. No model was
promoted; there was no commit, push, deployment, or additional training.

## Status summary

| # | Work area | Status | Evidence and remaining work |
|---|---|---|---|
| 1 | Image-model improvement | **PARTIALLY RESOLVED** | The horizontal-flip candidate exceeded the matching no-augmentation control on validation: accuracy 72.22% vs 65.40%, macro-F1 72.20% vs 65.39%, ROC-AUC 0.7922 vs 0.7215. Its one-time preserved-test result is 68.09% accuracy, 68.05% macro-F1, ROC-AUC 0.7598. The result is not independent; the candidate remains unpromoted. |
| 2 | Video model's all-FAKE failure | **PARTIALLY RESOLVED** | Training/inference preprocessing was aligned and the UI discloses the failure. The deployed model still classified all 20 historical test sequences as FAKE (50% accuracy, 33.33% macro-F1, ROC-AUC 0.47). New source-diverse video data and a new evaluation are required. See [3D CNN root-cause analysis](./3D_CNN_ROOT_CAUSE.md). |
| 3 | Website inference uses trained artifacts | **RESOLVED** | The app loads `models/trained_basic_cnn.keras` and `models/trained_3d_cnn.keras`, validates their shapes, and has no display-only prediction fallback. Both artifacts loaded through the validated loader; prior live upload smoke tests used the real artifacts. The app is currently running on loopback at port 8501; the leakage-aware candidate was not substituted. |
| 4 | Raw-to-processed image coverage | **PARTIALLY RESOLVED** | Existing lineage evidence identifies 29 raw files with no processed counterpart. The prior audit-time Haar detector found no face, but the original per-file reason was not persisted and cannot now be reconstructed. |
| 5 | Persistent preprocessing outcomes | **PARTIALLY RESOLVED** | [process_dataset.py](../preprocessing/process_dataset.py) now records each future outcome (`processed`, `no_face`, or `failed`) in JSONL, requires a new output directory, and excludes test by default. It was tested only on temporary fixtures, not rerun on user data. Historical outcomes remain unavailable. |
| 6 | Duplicate leakage and split integrity | **PARTIALLY RESOLVED** | The separate leakage-aware copy quarantines six training-side candidates, has no active exact cross-split duplicates, and preserves the 398 processed test files. Identity/source provenance is unavailable, and the test split has prior historical use; source independence is not established. |
| 7 | Active model artifact provenance | **UNRESOLVED** | The active Basic CNN hash was previously measured as `7450fd7d…`, while the earlier audit manifest records `4c795da1…`. The discrepancy predates the new candidate runs, but no matching training record proves its origin. The experimental candidate's hash and validation linkage are recorded separately. |
| 8 | Calibration and score interpretation | **PARTIALLY RESOLVED** | Brier score and 10-bin top-label ECE are now reported on validation and the one-time test run. Validation: 0.1901 / 0.0565; test: 0.2082 / 0.0952. These are descriptive only; no calibration parameters or thresholds were fitted, and the app continues to label scores uncalibrated. |
| 9 | Media input validation and cleanup | **RESOLVED** | Existing focused tests cover file types, upload limits, corrupt media, insufficient video frames, preprocessing, and temporary-file cleanup. The full core suite passes. |
| 10 | Model-load and inference failure handling | **RESOLVED** | The shared loader rejects missing or shape-incompatible artifacts; the app logs technical exceptions server-side and displays generic user-facing errors. Focused loader tests pass. |
| 11 | Optional AI assistant reliability | **RESOLVED** | The assistant remains optional, uses a 30-second request timeout with one retry, handles SDK timeout/rate-limit failures through `OpenAIError`, rejects malformed/empty responses, and does not display provider exception text. Assistant instructions and knowledge now reflect current experimental results. |
| 12 | Environment and reproducibility | **PARTIALLY RESOLVED** | Runtime versions were checked; the OpenCV pin now matches installed package metadata (`4.13.0.92`), and model/preprocessing paths are configurable. `pip check` found no broken requirements but warned about an invalid `~ip` distribution; a clean-environment install was not performed. |

## Frozen image candidate: one-time result

The horizontal-flip candidate was frozen for evaluation only after its current
model SHA-256 matched the existing validation report and all three validation
metrics exceeded the same-split no-augmentation baseline. It was **not**
promoted.

- Model SHA-256: `26a044909e28972e28489b2667798cb969605ced6664af3ca596354290d8106d`
- Dataset manifest SHA-256: `65720501d944113ee39030c6cf2310e6fd44c8a047d8c34e120d463e4615703a`
- Test membership SHA-256: `78e3cc35be93a11e33c775e2d9015f3ca0aabf71907bc0086b510d6b88b0c494`
- Test membership: 398 images (198 REAL, 200 FAKE)
- Fixed threshold: 0.5
- Accuracy: 68.09%; FAKE precision: 69.95%; FAKE recall: 64.00%; FAKE F1: 66.84%
- Macro-F1: 68.05%; ROC-AUC: 0.7598
- Confusion matrix (REAL/FAKE order): `[[143, 55], [72, 128]]`
- Brier score: 0.2082; top-label ECE (10 equal-width bins): 0.0952

Validation was used for checkpoint selection. At the selected epoch, training
accuracy was 81.08% versus validation accuracy of 72.22% (8.86 percentage
points). The test result is exploratory, not an independent estimate: source
and identity provenance is unavailable, and this preserved split has prior
historical use. Do not tune, calibrate, promote, or evaluate another candidate
on this split.

The final report and completed one-time guard are
[image_candidate_preserved_test_once.json](../evaluation/image_candidate_preserved_test_once.json)
and
[image_candidate_preserved_test_once.json.started](../evaluation/image_candidate_preserved_test_once.json.started).
The validation-only calibration report is
[image_candidate_validation_calibration.json](../evaluation/image_candidate_validation_calibration.json).

## Validation and environment

- Repository core tests: **52 passed**.
- Optional assistant tests: **9 passed**.
- Pylance syntax checks: no syntax errors in the changed Python files.
- The new preprocessing pipeline was exercised only with temporary fixtures;
  it was not run against raw or preserved test data.
- After approval, Streamlit was launched bound to `127.0.0.1:8501`; its
  `/_stcore/health` endpoint returned HTTP 200. No additional media upload was
  run in this continuation.
- Python 3.11.9, TensorFlow 2.21.0, NumPy 2.4.6, OpenCV 4.13.0.92, and
  Streamlit 1.61.1 were observed in the project environment. A clean install
  remains unverified.

## Remaining blockers

1. Establish image source/identity provenance and obtain a fresh independent
   image test set before making generalization or promotion claims.
2. Resolve the active Basic CNN artifact hash discrepancy with a trustworthy
   training record.
3. Obtain more source-diverse video training/validation data, then retrain and
   evaluate the video model; current all-FAKE behavior remains a known failure.
4. Historical per-file preprocessing failure reasons for the 29 unmatched raw
   images cannot be recovered because no outcome log was saved at the time.
