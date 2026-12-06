import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "preprocessing" / "build_source_disjoint_manifest.py"
SPEC = importlib.util.spec_from_file_location("build_source_disjoint_manifest", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class SourceDisjointManifestTests(unittest.TestCase):
    def test_manifest_marks_identity_unavailable_and_preserves_history(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_root = root / "images"
            video_root = root / "videos"
            output_path = root / "manifest.json"
            for split in ("train", "valid", "test"):
                for label in ("real", "fake"):
                    (image_root / split / label).mkdir(parents=True)

            (image_root / "train" / "real" / "sample.jpg").write_bytes(b"same")
            (image_root / "valid" / "real" / "duplicate.jpg").write_bytes(b"same")
            (video_root / "original" / "real").mkdir(parents=True)
            (video_root / "original" / "fake").mkdir(parents=True)
            (video_root / "original" / "real" / "035.mp4").write_bytes(b"real")
            (video_root / "original" / "real" / "036.mp4").write_bytes(b"real")
            (video_root / "original" / "fake" / "035_036.mp4").write_bytes(b"fake")

            with (
                patch.object(MODULE, "IMAGE_ROOT", image_root),
                patch.object(MODULE, "VIDEO_ROOT", video_root),
                patch.object(MODULE, "OUTPUT_JSON", output_path),
                patch.object(MODULE, "SOURCE_MANIFEST", root / "missing.json"),
            ):
                manifest = MODULE.build_manifest()
                MODULE.validate_manifest(manifest)

            self.assertTrue(output_path.is_file())

        self.assertTrue(manifest["historical_splits_preserved"])
        self.assertFalse(manifest["source_disjoint_claim"])
        self.assertFalse(manifest["new_split_created"])
        self.assertIn("verified person", manifest["missing_requirements"][0].lower())
        self.assertEqual(manifest["image"]["count"], 2)
        self.assertEqual(len(manifest["image"]["exact_duplicate_groups"]), 1)
        self.assertEqual(manifest["video"]["count"], 3)


if __name__ == "__main__":
    unittest.main()
