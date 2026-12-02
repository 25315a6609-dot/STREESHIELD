# 3D CNN Root-Cause Analysis

## Summary

The saved 3D CNN is a weak baseline. The current test run predicts every
test sequence as FAKE. Re-running evaluation from the saved artifact
produces probabilities in a narrow `0.5007-0.5014` range. This is reproducible
with the existing test data and does not require changing the 0.5 threshold.

## Evidence

- Test sequences: 20
- REAL sequences: 10
- FAKE sequences: 10
- Test source videos: 16
- Independent source-pair groups represented: 4
- Sequence-level accuracy: 50.00%
- Precision: 50.00%
- Recall: 100.00%
- FAKE-class F1-score: 66.67%
- REAL-class F1-score: 0.00%
- Macro F1-score: 33.33%
- ROC-AUC: 47.00%
- Confusion matrix: `[[0, 10], [0, 10]]`
- Video-level accuracy after averaging sequences from the same test video:
  50.00%
- Video-level macro F1-score: 33.33%
- Video-level confusion matrix: `[[0, 8], [0, 8]]`
- Video-level ROC-AUC: 54.69%

The complete machine-readable result is stored in
`evaluation/3d_cnn_test_metrics.json`.

## Confirmed causes

1. **Insufficient representative learning signal:** Training history remains
   near 50% validation accuracy and validation loss near `0.693`.
2. **Very small training set:** 80 sequences are available across 40 REAL and
   40 FAKE training sequences.
3. **Very small and correlated test set:** 20 sequences in 16 class/video
   folders reduce to only four source-pair groups because reversed fake-pair
   names reuse the same source videos. These are too few to support a stable
   comparison or a reliable claim of generalization.
4. **Sequence-level evaluation is not independent:** multiple sequence files
   can come from the same source video.
5. **The model collapses to the positive class:** every test probability is
   just above 0.5, so the model is not demonstrating class separation.

## Factors investigated but not confirmed as causes

- Class imbalance: the 3D training, validation, and test splits are balanced.
- Threshold choice: the failure persists at the existing natural 0.5 threshold.
- Test manipulation: the test set is unchanged.
- Tensor shape mismatch: the saved model input is
  `(None, 16, 128, 128, 3)` and test sequences match this shape.
- RGB/BGR mismatch: training sequences and app inference both use RGB
  normalization to the 0-1 range.
- Model loading mismatch: the app now resolves the same
  `models/trained_3d_cnn.keras` artifact used by evaluation; it no longer loads
  a separate model copy.

## Architectural interpretation

A Conv3D network is not inherently disproven. The observed failure is currently
better explained by limited sequence diversity and insufficient training signal
than by a single label mapping or threshold defect. The compact architecture
experiment below did not resolve that limitation.

The saved model has 17,073,281 parameters for only 80 training sequences. Its
flattened convolutional feature map feeds a large dense head, which is an
unfavorable capacity-to-data ratio. However, the near-chance training and
validation curves indicate that this run is not simply a high-training-
accuracy overfit; a smaller model is a reasonable experiment, not a proven fix.

## Required next experiments

1. Build a materially larger source-video-disjoint dataset.
2. Verify identity/source provenance rather than relying only on filenames.
3. Train with deterministic seeds and a saved validation-loss checkpoint.
4. Use stratified video-level cross-validation if enough source groups exist.
5. Report sequence-level and source-video-level metrics separately.
6. Use a validation set only for model and hyperparameter selection.
7. Use a held-out test set only once for final reporting.

The reported video-level measures group by class/video folder, not by
independent source-pair group. They should not be read as 16 independent
observations.

No improvement claim should be made until these experiments are executed and
measured.

## Compact architecture experiment (2026-12-02)

A lower-capacity candidate replaced the flattened 17.1M-parameter head with
three Conv3D blocks and global average pooling (75,089 trainable parameters).
It was trained on the same 80 training sequences with the existing 20-sequence
validation split. Training accuracy reached 62.50%, but validation accuracy
remained 50.00% for all 11 epochs; the best validation loss was 0.69366.

This candidate did not improve validation performance, so it was not evaluated
on the held-out test set and was not promoted to the application. The active
3D CNN remains the measured all-FAKE baseline, and the video page now states
this limitation directly. This experiment reinforces that changing model
capacity alone does not compensate for the current lack of independent
training/validation sources. A larger, provenance-verified source-video
dataset is still required before a reliable video model can be selected.
