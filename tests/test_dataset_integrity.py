import json
import os
import sys
import tempfile
import unittest

import cv2
import numpy as np


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREPROCESSING_DIR = os.path.join(PROJECT_ROOT, "preprocessing")

if PREPROCESSING_DIR not in sys.path:
    sys.path.insert(0, PREPROCESSING_DIR)

from dataset_integrity import (
    audit_source_grouping,
    exact_duplicate_report,
    missing_processed_images,
    near_duplicate_candidates,
    parse_fake_source_pair,
)
from build_corrected_image_split import (
    build_assignment as build_image_assignment,
    create_corrected_split,
)
from build_leakage_aware_image_dataset import (
    build_assignment as build_leakage_aware_assignment,
    create_corrected_split as create_leakage_aware_split,
    validate_output_dataset,
)


class DatasetIntegrityTests(unittest.TestCase):

    def test_corrected_processed_split_preserves_test_and_groups_duplicates(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source_root = os.path.join(temp_dir, "processed")
            output_root = os.path.join(temp_dir, "processed_corrected")
            for split_name in ("train", "valid", "test"):
                for class_name in ("real", "fake"):
                    os.makedirs(
                        os.path.join(source_root, split_name, class_name),
                        exist_ok=True,
                    )
            relative_files = [
                "train/fake/train_a.jpg",
                "valid/fake/valid_a.jpg",
                "test/fake/test_a.jpg",
                "test/real/test_b.jpg",
            ]
            for relative in relative_files:
                path = os.path.join(source_root, *relative.split("/"))
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as file:
                    file.write(relative.encode("utf-8"))

            manifest = {
                "confirmed_near_duplicate_image_groups": [
                    {
                        "id": "test-group",
                        "members": [
                            "train/fake/train_a.jpg",
                            "valid/fake/valid_a.jpg",
                        ],
                    }
                ]
            }
            files = {
                relative: os.path.join(source_root, *relative.split("/"))
                for relative in relative_files
            }
            assignment = build_image_assignment(files, manifest)
            self.assertEqual(
                assignment["valid/fake/valid_a.jpg"],
                "train/fake/valid_a.jpg",
            )
            self.assertEqual(
                assignment["test/real/test_b.jpg"],
                "test/real/test_b.jpg",
            )

            result = create_corrected_split(
                source_root,
                output_root,
                manifest,
            )
            self.assertEqual(result["source_images"], len(relative_files))
            self.assertEqual(result["copied_images"], len(relative_files))
            self.assertTrue(
                os.path.isfile(
                    os.path.join(output_root, "train", "fake", "valid_a.jpg")
                )
            )
            self.assertFalse(
                os.path.exists(
                    os.path.join(output_root, "valid", "fake", "valid_a.jpg")
                )
            )
            self.assertTrue(
                os.path.isfile(
                    os.path.join(output_root, "test", "real", "test_b.jpg")
                )
            )
            self.assertTrue(
                os.path.isfile(
                    os.path.join(source_root, "valid", "fake", "valid_a.jpg")
                )
            )

    def test_corrected_processed_split_refuses_existing_output(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            source_root = os.path.join(temp_dir, "processed")
            output_root = os.path.join(temp_dir, "processed_corrected")
            os.makedirs(os.path.join(source_root, "train", "fake"))
            os.makedirs(output_root)
            marker = os.path.join(output_root, "keep.txt")
            with open(marker, "w", encoding="utf-8") as file:
                file.write("preserve")

            with self.assertRaises(FileExistsError):
                create_corrected_split(
                    source_root,
                    output_root,
                    {"confirmed_near_duplicate_image_groups": []},
                )

            self.assertTrue(os.path.isfile(marker))

    def test_leakage_aware_copy_quarantines_training_sides_and_preserves_test(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            raw_root = os.path.join(temp_dir, "raw")
            source_root = os.path.join(temp_dir, "processed")
            output_root = os.path.join(temp_dir, "processed_leakage_aware")
            relative_files = [
                "train/fake/train_a.jpg",
                "valid/fake/valid_a.jpg",
                "train/fake/train_test_pair.jpg",
                "test/fake/test_pair.jpg",
                "train/real/train_uncertain.jpg",
                "valid/real/valid_uncertain.jpg",
                "train/real/train_clean.jpg",
                "valid/fake/valid_extra.jpg",
                "test/real/test_b.jpg",
            ]
            for index, relative in enumerate(relative_files):
                image = np.random.default_rng(index).integers(
                    0,
                    256,
                    size=(32, 32, 3),
                    dtype=np.uint8,
                )
                for root in (raw_root, source_root):
                    path = os.path.join(root, *relative.split("/"))
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    self.assertTrue(cv2.imwrite(path, image))

            manifest = {
                "split_policy": {
                    "test_membership": "preserve exactly",
                },
                "confirmed_near_duplicate_image_groups": [
                    {
                        "id": "confirmed-train-valid",
                        "members": [
                            "train/fake/train_a.jpg",
                            "valid/fake/valid_a.jpg",
                        ],
                    },
                    {
                        "id": "confirmed-train-test",
                        "members": [
                            "train/fake/train_test_pair.jpg",
                            "test/fake/test_pair.jpg",
                        ],
                    },
                ],
                "unresolved_cross_split_candidates": [
                    {
                        "id": "unresolved-real-pair",
                        "members": [
                            "train/real/train_uncertain.jpg",
                            "valid/real/valid_uncertain.jpg",
                        ],
                    }
                ],
                "quarantine_training_members": [
                    "train/fake/train_a.jpg",
                    "train/fake/train_test_pair.jpg",
                    "train/real/train_uncertain.jpg",
                ],
            }

            assignment, quarantine, _ = build_leakage_aware_assignment(
                {
                    relative: os.path.join(source_root, *relative.split("/"))
                    for relative in relative_files
                },
                manifest,
            )
            self.assertEqual(len(assignment), len(relative_files))
            self.assertEqual(len(quarantine), 3)
            self.assertEqual(
                assignment["train/fake/train_test_pair.jpg"],
                "quarantine/train/fake/train_test_pair.jpg",
            )

            original_test_hashes = {}
            for relative in relative_files:
                if relative.startswith("test/"):
                    with open(
                        os.path.join(source_root, *relative.split("/")),
                        "rb",
                    ) as file:
                        original_test_hashes[relative] = file.read()
            result = create_leakage_aware_split(
                source_root,
                output_root,
                manifest,
                raw_root,
            )
            self.assertEqual(result["counts"]["raw_images"], len(relative_files))
            self.assertEqual(result["counts"]["quarantined_images"], 3)
            self.assertIs(result["test_membership_preserved"], True)
            self.assertEqual(
                result["test_membership"],
                sorted(
                    relative
                    for relative in relative_files
                    if relative.startswith("test/")
                ),
            )
            self.assertTrue(
                os.path.isfile(
                    os.path.join(
                        output_root,
                        "quarantine",
                        "train",
                        "fake",
                        "train_test_pair.jpg",
                    )
                )
            )
            self.assertTrue(
                os.path.isfile(
                    os.path.join(
                        source_root,
                        "train",
                        "fake",
                        "train_test_pair.jpg",
                    )
                )
            )
            self.assertFalse(
                os.path.exists(
                    os.path.join(
                        output_root,
                        "train",
                        "fake",
                        "train_test_pair.jpg",
                    )
                )
            )

            for relative, expected_bytes in original_test_hashes.items():
                with open(
                    os.path.join(output_root, *relative.split("/")),
                    "rb",
                ) as file:
                    self.assertEqual(file.read(), expected_bytes)

            report = validate_output_dataset(
                source_root,
                output_root,
                manifest,
                raw_root,
            )
            self.assertTrue(report["valid"], report["issues"])
            self.assertTrue(report["test_membership_preserved"])
            self.assertEqual(report["quarantined_images"], 3)

    def test_review_manifest_contains_all_confirmed_groups_and_quarantine(self):
        manifest_path = os.path.join(
            PREPROCESSING_DIR,
            "dataset_source_manifest.json",
        )
        with open(manifest_path, "r", encoding="utf-8") as file:
            manifest = json.load(file)

        self.assertEqual(manifest["schema_version"], 2)
        self.assertEqual(
            len(manifest["confirmed_near_duplicate_image_groups"]),
            5,
        )
        self.assertEqual(
            len(manifest["unresolved_cross_split_candidates"]),
            1,
        )
        self.assertEqual(len(manifest["quarantine_training_members"]), 6)
        self.assertTrue(
            all(
                member.startswith("train/")
                for member in manifest["quarantine_training_members"]
            )
        )

    def test_existing_video_filename_patterns_are_supported(self):
        supported = [
            "134_192",
            "210_241",
            "284_263",
            "055_147",
            "944_945",
        ]

        for fake_name in supported:
            with self.subTest(fake_name=fake_name):
                pair = parse_fake_source_pair(fake_name)
                self.assertIsNotNone(pair)
                self.assertEqual(len(pair), 2)

        self.assertIsNone(parse_fake_source_pair("odd_name"))
        self.assertIsNone(parse_fake_source_pair("123_abc"))

    def test_confirmed_image_groups_preserve_test_set_in_plan(self):
        plan_module_path = os.path.join(
            PREPROCESSING_DIR,
            "plan_image_split.py",
        )
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "plan_image_split",
            plan_module_path,
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        manifest = {
            "split_policy": {"test_membership": "preserve exactly"},
            "confirmed_near_duplicate_image_groups": [
                {
                    "id": "test-group",
                    "members": [
                        "train/fake/example_a.jpg",
                        "valid/fake/example_b.jpg",
                    ],
                    "identity_origin_claim": "not established",
                }
            ],
            "unresolved_cross_split_candidates": [],
            "quarantine_training_members": [
                "train/fake/example_a.jpg",
            ],
        }

        files = {
            "train/fake/example_a.jpg": None,
            "valid/fake/example_b.jpg": None,
            "test/fake/test.jpg": None,
        }
        plan = module.build_plan(manifest, files)

        self.assertTrue(plan["test_membership_preserved"])
        self.assertEqual(
            len(plan["confirmed_groups"]),
            1,
        )
        self.assertEqual(
            plan["confirmed_groups"][0]["active_split"],
            "valid",
        )

    def test_exact_duplicate_detection(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            first = os.path.join(temp_dir, "first.jpg")
            second = os.path.join(temp_dir, "second.jpg")

            image = np.zeros((16, 16, 3), dtype=np.uint8)
            cv2.imwrite(first, image)
            cv2.imwrite(second, image)

            duplicate_groups = exact_duplicate_report([first, second])

            self.assertEqual(len(duplicate_groups), 1)
            group = next(iter(duplicate_groups.values()))
            self.assertCountEqual(group, [first, second])

    def test_near_duplicate_detection_is_available(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            first = os.path.join(temp_dir, "first.jpg")
            second = os.path.join(temp_dir, "second.jpg")

            image = np.zeros((64, 64, 3), dtype=np.uint8)
            image[:, :, 1] = 255

            cv2.imwrite(first, image)
            cv2.imwrite(second, image)

            candidates = near_duplicate_candidates(
                [first, second],
                max_distance=5,
            )

            self.assertEqual(len(candidates), 1)
            self.assertEqual(candidates[0]["distance"], 0)

    def test_missing_processed_images_are_reported(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            raw_root = os.path.join(temp_dir, "raw")
            processed_root = os.path.join(temp_dir, "processed")

            for split_name in ("train", "valid", "test"):
                for class_name in ("real", "fake"):
                    os.makedirs(
                        os.path.join(raw_root, split_name, class_name),
                    )
                    os.makedirs(
                        os.path.join(processed_root, split_name, class_name),
                    )

            missing_name = "raw-only.jpg"
            cv2.imwrite(
                os.path.join(
                    raw_root,
                    "train",
                    "real",
                    missing_name,
                ),
                np.zeros((16, 16, 3), dtype=np.uint8),
            )

            missing = missing_processed_images(
                raw_root,
                processed_root,
            )

            self.assertEqual(len(missing), 1)
            self.assertEqual(missing[0]["filename"], missing_name)

    def test_unrecognized_and_orphan_fake_source_names(self):
        self.assertIsNone(parse_fake_source_pair("odd_name"))
        self.assertEqual(
            parse_fake_source_pair("134_192"),
            ("134", "192"),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            split_root = os.path.join(temp_dir, "split_sequences")

            os.makedirs(
                os.path.join(split_root, "train", "fake", "134_192")
            )
            os.makedirs(
                os.path.join(split_root, "train", "real", "134")
            )

            result = audit_source_grouping(split_root)

            self.assertIn(
                "192",
                result["missing_real_sources"][0]["missing_real_sources"],
            )

    def test_split_overlap_is_detected(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            split_root = os.path.join(temp_dir, "split_sequences")

            os.makedirs(
                os.path.join(split_root, "train", "real", "055")
            )
            os.makedirs(
                os.path.join(split_root, "test", "real", "055")
            )

            result = audit_source_grouping(split_root)

            self.assertEqual(
                len(result["cross_split_names"]),
                1,
            )
            self.assertEqual(
                result["cross_split_names"][0]["video"],
                "055",
            )


if __name__ == "__main__":
    unittest.main()
