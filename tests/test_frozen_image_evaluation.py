from pathlib import Path
import tempfile
import unittest

from evaluation.evaluate_frozen_image_candidate_once import (
    sha256_file,
    validate_frozen_evaluation_inputs,
    verify_test_membership,
)


class FrozenImageEvaluationTests(unittest.TestCase):
    def _create_test_image(self, root, relative_path="test/real/image.jpg"):
        image_path = root / relative_path
        image_path.parent.mkdir(parents=True, exist_ok=True)
        image_path.write_bytes(b"test")
        return image_path

    def _manifest(self, root, relative_paths):
        return {
            "test_membership_preserved": True,
            "test_content_preserved": True,
            "test_membership": list(relative_paths),
            "files": [
                {
                    "output_relative_path": relative_path,
                    "output_sha256": sha256_file(root / relative_path),
                }
                for relative_path in relative_paths
            ],
        }

    def test_requires_exact_preserved_test_membership(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            self._create_test_image(root)
            manifest = self._manifest(root, ["test/real/image.jpg"])

            paths = verify_test_membership(root, manifest)

            self.assertEqual(paths, ["test/real/image.jpg"])
            self._create_test_image(root, "test/fake/extra.jpg")
            with self.assertRaisesRegex(ValueError, "test/fake/extra.jpg"):
                verify_test_membership(
                    root,
                    manifest,
                )

    def test_rejects_modified_test_image_contents(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_path = self._create_test_image(root)
            manifest = self._manifest(root, ["test/real/image.jpg"])
            image_path.write_bytes(b"modified")

            with self.assertRaisesRegex(
                ValueError,
                "SHA-256 mismatch.*test/real/image.jpg",
            ):
                verify_test_membership(root, manifest)

    def test_rejects_missing_manifest_hash(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            self._create_test_image(root)
            manifest = self._manifest(root, ["test/real/image.jpg"])
            del manifest["files"][0]["output_sha256"]

            with self.assertRaisesRegex(
                ValueError,
                "output_sha256.*test/real/image.jpg",
            ):
                verify_test_membership(root, manifest)

    def test_rejects_missing_test_file(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            (root / "test" / "real").mkdir(parents=True)
            relative_path = "test/real/missing.jpg"
            manifest = {
                "test_membership_preserved": True,
                "test_content_preserved": True,
                "test_membership": [relative_path],
                "files": [{
                    "output_relative_path": relative_path,
                    "output_sha256": "0" * 64,
                }],
            }

            with self.assertRaisesRegex(
                FileNotFoundError,
                "test/real/missing.jpg",
            ):
                verify_test_membership(root, manifest)

    def test_rejects_duplicate_manifest_file_entries(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            self._create_test_image(root)
            manifest = self._manifest(root, ["test/real/image.jpg"])
            manifest["files"].append(dict(manifest["files"][0]))

            with self.assertRaisesRegex(
                ValueError,
                "Duplicate manifest entries.*test/real/image.jpg",
            ):
                verify_test_membership(root, manifest)

    def test_rejects_duplicate_test_membership_entries(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            self._create_test_image(root)
            manifest = self._manifest(root, ["test/real/image.jpg"])
            manifest["test_membership"].append("test/real/image.jpg")

            with self.assertRaisesRegex(
                ValueError,
                "Duplicate preserved test membership.*test/real/image.jpg",
            ):
                verify_test_membership(root, manifest)

    def test_requires_manifest_to_confirm_preserved_test_content(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            self._create_test_image(root)
            manifest = self._manifest(root, ["test/real/image.jpg"])
            manifest["test_content_preserved"] = False

            with self.assertRaisesRegex(ValueError, "preserved test content"):
                verify_test_membership(root, manifest)

    def test_refuses_a_second_run_if_output_already_exists(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            freeze_path = root / "frozen.json"
            output_path = root / "result.json"
            started_path = root / "result.json.started"
            output_path.write_text("{}", encoding="utf-8")

            with self.assertRaisesRegex(FileExistsError, "overwrite"):
                validate_frozen_evaluation_inputs(
                    freeze_path,
                    root,
                    output_path,
                    started_path,
                )


if __name__ == "__main__":
    unittest.main()
