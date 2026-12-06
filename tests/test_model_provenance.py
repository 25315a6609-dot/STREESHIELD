import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = PROJECT_ROOT / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from model_provenance import sha256_file, model_runtime_metadata


class ModelProvenanceTests(unittest.TestCase):
    def test_sha256_is_stable(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artifact.bin"
            path.write_bytes(b"streesheild")
            self.assertEqual(
                sha256_file(str(path)),
                sha256_file(str(path)),
            )

    def test_missing_artifact_is_reported_not_invented(self):
        metadata = model_runtime_metadata("/missing/model.keras")
        self.assertFalse(metadata["available"])
        self.assertIsNone(metadata["sha256"])


if __name__ == "__main__":
    unittest.main()
