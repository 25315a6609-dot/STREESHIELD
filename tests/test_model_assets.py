from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = PROJECT_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from model_assets import load_model_artifact, resolve_model_paths


class ModelAssetTests(unittest.TestCase):
    def test_default_paths_use_repository_trained_artifacts(self):
        image_path, video_path = resolve_model_paths(str(PROJECT_ROOT))

        self.assertEqual(
            image_path,
            str(PROJECT_ROOT / "models" / "trained_basic_cnn.keras"),
        )
        self.assertEqual(
            video_path,
            str(PROJECT_ROOT / "models" / "trained_3d_cnn.keras"),
        )

    def test_model_paths_can_be_overridden_for_reproducible_runs(self):
        with patch.dict(
            "os.environ",
            {
                "STREESHIELD_BASIC_CNN_MODEL": "custom-image.keras",
                "STREESHIELD_CNN3D_MODEL": "custom-video.keras",
            },
        ):
            self.assertEqual(
                resolve_model_paths(str(PROJECT_ROOT)),
                ("custom-image.keras", "custom-video.keras"),
            )

    def test_loads_only_an_existing_artifact_with_expected_shapes(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "model.keras"
            model_path.write_bytes(b"fixture")
            model = SimpleNamespace(
                input_shape=(None, 128, 128, 3),
                output_shape=(None, 1),
            )
            loader = Mock(return_value=model)

            loaded = load_model_artifact(
                str(model_path),
                (None, 128, 128, 3),
                (None, 1),
                loader,
            )

            self.assertIs(loaded, model)
            loader.assert_called_once_with(str(model_path), compile=False)

    def test_missing_model_fails_before_loading(self):
        loader = Mock()

        with self.assertRaisesRegex(FileNotFoundError, "not found"):
            load_model_artifact(
                "missing.keras",
                (None, 128, 128, 3),
                (None, 1),
                loader,
            )

        loader.assert_not_called()

    def test_incompatible_model_shape_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            model_path = Path(temporary_directory) / "model.keras"
            model_path.write_bytes(b"fixture")
            loader = Mock(return_value=SimpleNamespace(
                input_shape=(None, 64, 64, 3),
                output_shape=(None, 1),
            ))

            with self.assertRaisesRegex(ValueError, "input shape"):
                load_model_artifact(
                    str(model_path),
                    (None, 128, 128, 3),
                    (None, 1),
                    loader,
                )


if __name__ == "__main__":
    unittest.main()
