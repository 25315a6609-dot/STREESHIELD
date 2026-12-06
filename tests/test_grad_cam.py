import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = PROJECT_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from grad_cam import generate_grad_cam


class GradCamTests(unittest.TestCase):
    def test_rejects_invalid_image_shape(self):
        model = object()
        with self.assertRaisesRegex(ValueError, "4D"):
            generate_grad_cam(model, np.zeros((128, 128, 3), dtype=np.float32))

    def test_rejects_model_without_conv_layer(self):
        import tensorflow as tf

        model = tf.keras.Sequential([
            tf.keras.layers.Input((8, 8, 3)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(1),
        ])
        with self.assertRaisesRegex(ValueError, "Conv2D"):
            generate_grad_cam(model, np.zeros((1, 8, 8, 3), dtype=np.float32))

    def test_generates_finite_input_aligned_attribution(self):
        import tensorflow as tf

        model = tf.keras.Sequential([
            tf.keras.layers.Input((16, 16, 3)),
            tf.keras.layers.Conv2D(
                2,
                1,
                activation="relu",
                kernel_initializer="ones",
                use_bias=False,
            ),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(
                1,
                activation="sigmoid",
                kernel_initializer="ones",
                use_bias=False,
            ),
        ])
        image = np.ones((1, 16, 16, 3), dtype=np.float32)
        overlay, heatmap = generate_grad_cam(model, image)

        self.assertEqual(overlay.shape, (16, 16, 3))
        self.assertEqual(heatmap.shape, (16, 16, 3))
        self.assertTrue(np.isfinite(heatmap).all())
        self.assertGreater(np.count_nonzero(heatmap), 0)

    def test_attribution_targets_requested_binary_class(self):
        import tensorflow as tf

        model = tf.keras.Sequential([
            tf.keras.layers.Input((16, 16, 3)),
            tf.keras.layers.Conv2D(2, 1, use_bias=False),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(1, activation="sigmoid", use_bias=False),
        ])
        model.layers[0].set_weights([
            np.array(
                [[[[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]]],
                dtype=np.float32,
            )
        ])
        model.layers[-1].set_weights([
            np.array([[1.0], [-1.0]], dtype=np.float32)
        ])
        image = np.zeros((1, 16, 16, 3), dtype=np.float32)
        image[:, :, :8, 0] = 1.0
        image[:, :, 8:, 1] = 1.0

        _, fake_heatmap = generate_grad_cam(
            model,
            image,
            target_class="FAKE",
        )
        _, real_heatmap = generate_grad_cam(
            model,
            image,
            target_class="REAL",
        )

        self.assertFalse(np.array_equal(fake_heatmap, real_heatmap))

    def test_rejects_unknown_target_class(self):
        import tensorflow as tf

        model = tf.keras.Sequential([
            tf.keras.layers.Input((8, 8, 3)),
            tf.keras.layers.Conv2D(2, 1),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ])
        with self.assertRaisesRegex(ValueError, "target_class"):
            generate_grad_cam(
                model,
                np.zeros((1, 8, 8, 3), dtype=np.float32),
                target_class="UNKNOWN",
            )


if __name__ == "__main__":
    unittest.main()
