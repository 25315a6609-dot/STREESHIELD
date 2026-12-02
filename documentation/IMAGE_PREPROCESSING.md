# Uploaded Image Preprocessing

## Pipeline

Every uploaded image follows the same pipeline, regardless of dimensions:

1. Decode bytes with OpenCV.
2. Convert to grayscale.
3. Run Haar face detection.
4. Select the largest detected face.
5. Crop the face.
6. Resize to `128x128`.
7. Convert BGR to RGB.
8. Convert pixels from `uint8` to `float32`.
9. Normalize pixels from `0-255` to `0-1`.
10. Add the batch dimension for shape `(1, 128, 128, 3)`.

## Training compatibility

The training dataset pipeline also detects the largest face, resizes to
`128x128`, converts BGR to RGB, normalizes to `0-1`, and supplies a
`128x128x3` tensor.

The app uses the training-compatible detector settings:

- `scaleFactor=1.1`
- `minNeighbors=5`
- `minSize=(30, 30)`

## 128x128 uploads

A 128x128 upload is no longer treated as evidence that it was already
processed. It is decoded and passed through face detection and cropping.

## Remaining limitation

Haar face detection can miss faces, detect false positives, or select the
wrong face in some images. The model receives no prediction if no usable face
is detected.
