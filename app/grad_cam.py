import cv2
import numpy as np
import tensorflow as tf


def generate_grad_cam(
    model,
    image_batch,
    conv_layer_name=None,
    target_class=None,
):
    if image_batch is None:
        raise ValueError("Grad-CAM requires a preprocessed image.")
    if not isinstance(image_batch, np.ndarray) or image_batch.ndim != 4:
        raise ValueError("Grad-CAM input must be a 4D image batch.")

    conv_layers = [
        layer for layer in model.layers
        if isinstance(layer, tf.keras.layers.Conv2D)
    ]
    if not conv_layers:
        raise ValueError("The model has no Conv2D layer suitable for Grad-CAM.")

    selected_name = conv_layer_name
    if selected_name is not None:
        selected = next(
            (layer for layer in conv_layers if layer.name == selected_name),
            None,
        )
        if selected is None:
            raise ValueError("The requested Grad-CAM convolution layer is unavailable.")
    else:
        selected = conv_layers[-1]

    with tf.GradientTape() as tape:
        activations = image_batch
        conv_output = None
        for layer in model.layers:
            activations = layer(activations)
            if layer is selected:
                conv_output = activations
        prediction = activations
        if target_class is None:
            target_is_fake = prediction[0, 0] >= 0.5
        elif target_class == "FAKE":
            target_is_fake = True
        elif target_class == "REAL":
            target_is_fake = False
        else:
            raise ValueError("target_class must be 'REAL' or 'FAKE'.")
        fake_score = prediction[0, 0]
        loss = tf.where(target_is_fake, fake_score, 1.0 - fake_score)

    gradients = tape.gradient(loss, conv_output)
    if gradients is None:
        raise ValueError("Grad-CAM gradients could not be computed.")

    weights = tf.reduce_mean(gradients, axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_output[0] * weights, axis=-1)
    heatmap = tf.nn.relu(heatmap)
    heatmap -= tf.reduce_min(heatmap)
    maximum = tf.reduce_max(heatmap)
    if float(maximum.numpy()) > 0:
        heatmap /= maximum

    heatmap = heatmap.numpy()
    heatmap = cv2.resize(
        heatmap,
        (image_batch.shape[2], image_batch.shape[1]),
        interpolation=cv2.INTER_CUBIC,
    )
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_VIRIDIS)

    original = np.uint8(np.clip(image_batch[0] * 255.0, 0, 255))
    original_bgr = cv2.cvtColor(original, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(original_bgr, 0.58, heatmap, 0.42, 0)
    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), heatmap
