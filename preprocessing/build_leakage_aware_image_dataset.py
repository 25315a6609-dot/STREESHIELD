import collections
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ROOT = Path(
    os.getenv(
        "STREESHIELD_IMAGE_RAW_DATASET",
        r"D:\STREESHIELD_Dataset",
    )
)
SOURCE_ROOT = Path(
    os.getenv(
        "STREESHIELD_IMAGE_PROCESSED_DATASET",
        str(RAW_ROOT / "processed"),
    )
)
OUTPUT_ROOT = Path(
    os.getenv(
        "STREESHIELD_IMAGE_CORRECTED_SPLIT_OUTPUT",
        str(RAW_ROOT / "processed_leakage_aware"),
    )
)
MANIFEST_PATH = Path(
    os.getenv(
        "STREESHIELD_IMAGE_SOURCE_MANIFEST",
        str(PROJECT_ROOT / "preprocessing" / "dataset_source_manifest.json"),
    )
)

SPLITS = ("train", "valid", "test")
CLASSES = ("real", "fake")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def image_files(root):
    root = Path(root)
    files = {}
    for split_name in SPLITS:
        for class_name in CLASSES:
            class_path = root / split_name / class_name
            if not class_path.is_dir():
                raise FileNotFoundError(
                    f"Missing image directory: {class_path}"
                )
            for path in sorted(class_path.iterdir()):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    relative = f"{split_name}/{class_name}/{path.name}"
                    if relative in files:
                        raise ValueError(f"Duplicate relative image path: {relative}")
                    files[relative] = path
    if not files:
        raise ValueError(f"No images found under: {root}")
    return files


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_decodes(path):
    encoded = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    return cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED) is not None


def validate_member_path(relative):
    parts = relative.split("/")
    if (
        len(parts) != 3
        or parts[0] not in SPLITS
        or parts[1] not in CLASSES
        or Path(parts[2]).name != parts[2]
        or Path(parts[2]).suffix.lower() not in IMAGE_EXTENSIONS
    ):
        raise ValueError(f"Invalid manifest image path: {relative}")


def quarantine_members(manifest, files):
    confirmed = manifest.get("confirmed_near_duplicate_image_groups")
    unresolved = manifest.get("unresolved_cross_split_candidates")
    declared_quarantine = manifest.get("quarantine_training_members")
    if not isinstance(confirmed, list) or not isinstance(unresolved, list):
        raise ValueError("Manifest must list confirmed and unresolved groups.")
    if not isinstance(declared_quarantine, list):
        raise ValueError("Manifest must declare quarantine_training_members.")

    derived_quarantine = set()
    group_ids = set()
    group_records = []

    for group in confirmed:
        group_id = group.get("id")
        members = group.get("members")
        if not group_id or group_id in group_ids or not isinstance(members, list):
            raise ValueError("Confirmed groups require unique IDs and member lists.")
        group_ids.add(group_id)
        if len(members) < 2 or len(set(members)) != len(members):
            raise ValueError(f"Confirmed group {group_id} has invalid members.")
        missing = set(members).difference(files)
        if missing:
            raise FileNotFoundError(
                f"Confirmed group {group_id} has missing processed files: "
                f"{', '.join(sorted(missing))}"
            )
        for member in members:
            validate_member_path(member)
        labels = {member.split("/")[1] for member in members}
        if len(labels) != 1:
            raise ValueError(f"Confirmed group {group_id} spans class labels.")

        training_members = {member for member in members if member.startswith("train/")}
        if not training_members:
            raise ValueError(
                f"Confirmed group {group_id} has no training-side member to quarantine."
            )
        derived_quarantine.update(training_members)
        group_records.append({
            "id": group_id,
            "members": sorted(members),
            "kind": "confirmed_near_duplicate",
        })

    for candidate in unresolved:
        candidate_id = candidate.get("id")
        members = candidate.get("members")
        if (
            not candidate_id
            or candidate_id in group_ids
            or not isinstance(members, list)
            or len(members) != 2
            or len(set(members)) != 2
        ):
            raise ValueError("Unresolved candidates require unique IDs and two members.")
        group_ids.add(candidate_id)
        missing = set(members).difference(files)
        if missing:
            raise FileNotFoundError(
                f"Unresolved candidate {candidate_id} has missing processed files: "
                f"{', '.join(sorted(missing))}"
            )
        for member in members:
            validate_member_path(member)
        labels = {member.split("/")[1] for member in members}
        if len(labels) != 1:
            raise ValueError(f"Unresolved candidate {candidate_id} spans class labels.")

        training_members = {member for member in members if member.startswith("train/")}
        if len(training_members) != 1:
            raise ValueError(
                f"Unresolved candidate {candidate_id} must have one training-side member."
            )
        derived_quarantine.update(training_members)
        group_records.append({
            "id": candidate_id,
            "members": sorted(members),
            "kind": "unresolved_candidate",
        })

    for member in declared_quarantine:
        validate_member_path(member)
    if len(set(declared_quarantine)) != len(declared_quarantine):
        raise ValueError("Manifest quarantine list contains duplicates.")
    if set(declared_quarantine) != derived_quarantine:
        missing = sorted(derived_quarantine.difference(declared_quarantine))
        extra = sorted(set(declared_quarantine).difference(derived_quarantine))
        raise ValueError(
            "Manifest quarantine list does not match reviewed groups. "
            f"Missing: {missing}; extra: {extra}"
        )
    if not derived_quarantine.issubset(files):
        missing = sorted(derived_quarantine.difference(files))
        raise FileNotFoundError(
            f"Quarantine members are missing from processed input: {missing}"
        )
    return derived_quarantine, group_records


def build_assignment(files, manifest):
    quarantine, group_records = quarantine_members(manifest, files)
    assignment = {}
    for relative in sorted(files):
        destination = (
            f"quarantine/{relative}"
            if relative in quarantine
            else relative
        )
        assignment[relative] = destination
    if len(set(assignment.values())) != len(assignment):
        raise ValueError("Dataset assignment contains duplicate output paths.")

    for group in group_records:
        active_splits = {
            assignment[member].split("/", 1)[0]
            for member in group["members"]
            if not assignment[member].startswith("quarantine/")
        }
        if len(active_splits) != 1:
            raise ValueError(
                f"Group {group['id']} still crosses active splits: "
                f"{sorted(active_splits)}"
            )
    return assignment, quarantine, group_records


def split_counts(files, assignment=None):
    counts = collections.Counter()
    for relative in files:
        split_name, class_name, _ = relative.split("/", 2)
        if assignment and assignment[relative].startswith("quarantine/"):
            split_name = "quarantine"
        counts[(split_name, class_name)] += 1
    return {
        f"{split_name}/{class_name}": count
        for (split_name, class_name), count in sorted(counts.items())
    }


def exact_duplicate_groups(files, split_for):
    by_hash = collections.defaultdict(list)
    for relative, path in files.items():
        by_hash[sha256_file(path)].append((split_for(relative), relative))
    return [
        {
            "sha256": digest,
            "members": sorted(relative for _, relative in members),
            "splits": sorted({split_name for split_name, _ in members}),
        }
        for digest, members in by_hash.items()
        if len(members) > 1
    ]


def validate_source_and_plan(raw_files, processed_files, assignment, manifest):
    raw_members = set(raw_files)
    processed_members = set(processed_files)
    missing_processed = sorted(raw_members.difference(processed_members))
    orphan_processed = sorted(processed_members.difference(raw_members))
    if orphan_processed:
        raise ValueError(
            "Processed images without raw counterparts: "
            + ", ".join(orphan_processed[:20])
        )

    source_test = {
        relative for relative in processed_members
        if relative.startswith("test/")
    }
    output_test = {
        relative for relative, destination in assignment.items()
        if destination.startswith("test/")
    }
    if source_test != output_test:
        raise ValueError("The existing processed test membership changed.")

    quarantine, group_records = quarantine_members(manifest, processed_files)
    if any(member.startswith("test/") for member in quarantine):
        raise ValueError("The manifest must never quarantine a test image.")
    for group in group_records:
        active_splits = {
            assignment[member].split("/", 1)[0]
            for member in group["members"]
            if not assignment[member].startswith("quarantine/")
        }
        if len(active_splits) != 1:
            raise ValueError(
                f"Group {group['id']} crosses active splits: {sorted(active_splits)}"
            )

    raw_exact = exact_duplicate_groups(
        raw_files,
        lambda relative: relative.split("/", 1)[0],
    )
    active_processed = {
        relative: path
        for relative, path in processed_files.items()
        if not assignment[relative].startswith("quarantine/")
    }
    active_processed_exact = exact_duplicate_groups(
        active_processed,
        lambda relative: assignment[relative].split("/", 1)[0],
    )
    raw_cross_split_exact = []
    for group in raw_exact:
        active_splits = sorted({
            assignment[member].split("/", 1)[0]
            for member in group["members"]
            if not assignment[member].startswith("quarantine/")
        })
        if len(active_splits) > 1:
            raw_cross_split_exact.append({
                **group,
                "active_splits": active_splits,
            })
    cross_split_exact = raw_cross_split_exact + [
        group for group in active_processed_exact
        if len(group["splits"]) > 1
    ]
    if cross_split_exact:
        raise ValueError(
            "Exact duplicate image content remains across active splits."
        )
    return {
        "missing_processed": missing_processed,
        "orphan_processed": orphan_processed,
        "raw_exact_duplicate_groups": raw_exact,
        "active_processed_exact_duplicate_groups": active_processed_exact,
        "cross_split_exact_duplicate_groups": cross_split_exact,
        "group_records": group_records,
        "quarantine": quarantine,
    }


def create_corrected_split(source_root, output_root, manifest, raw_root):
    source_root = Path(source_root).resolve()
    output_root = Path(output_root).resolve()
    raw_root = Path(raw_root).resolve()

    if output_root == source_root or source_root in output_root.parents:
        raise ValueError("Corrected output must not be inside the processed source.")
    if output_root == raw_root:
        raise ValueError("Corrected output must not replace the raw dataset root.")
    if output_root.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing corrected dataset: {output_root}"
        )

    raw_files = image_files(raw_root)
    processed_files = image_files(source_root)
    assignment, quarantine, group_records = build_assignment(
        processed_files,
        manifest,
    )
    validation = validate_source_and_plan(
        raw_files,
        processed_files,
        assignment,
        manifest,
    )

    invalid_raw = [
        relative for relative, path in raw_files.items()
        if not image_decodes(path)
    ]
    invalid_processed = [
        relative for relative, path in processed_files.items()
        if not image_decodes(path)
    ]
    if invalid_raw or invalid_processed:
        raise ValueError(
            "Input contains undecodable images. "
            f"Raw: {invalid_raw}; processed: {invalid_processed}"
        )

    records = []
    raw_by_relative = raw_files
    for relative in sorted(raw_by_relative):
        raw_path = raw_by_relative[relative]
        processed_path = processed_files.get(relative)
        destination = assignment.get(relative)
        records.append({
            "raw_relative_path": relative,
            "label": relative.split("/")[1].upper(),
            "label_source": "raw directory name",
            "source_split": relative.split("/", 1)[0],
            "raw_sha256": sha256_file(raw_path),
            "raw_bytes": raw_path.stat().st_size,
            "processed_relative_path": relative if processed_path else None,
            "processed_sha256": (
                sha256_file(processed_path) if processed_path else None
            ),
            "processed_bytes": (
                processed_path.stat().st_size if processed_path else None
            ),
            "processing_status": (
                "processed_counterpart_present"
                if processed_path
                else "missing_processed_counterpart"
            ),
            "disposition": (
                "quarantined_from_training"
                if relative in quarantine
                else ("included" if processed_path else "not_available")
            ),
            "output_relative_path": destination,
            "output_sha256": (
                sha256_file(processed_path) if processed_path else None
            ),
        })

    exact_source_duplicates = {
        "raw": validation["raw_exact_duplicate_groups"],
        "active_processed": validation[
            "active_processed_exact_duplicate_groups"
        ],
    }

    output_root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="streesheild-image-leakage-",
        dir=str(output_root.parent),
    ) as temporary_directory:
        staging_root = Path(temporary_directory) / "dataset"
        for source_relative, source_path in processed_files.items():
            destination_relative = assignment[source_relative]
            destination_path = staging_root / Path(destination_relative)
            destination_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, destination_path)
            if sha256_file(source_path) != sha256_file(destination_path):
                raise RuntimeError(
                    f"Copied file hash mismatch: {source_relative}"
                )

        source_test_hashes = {
            relative: sha256_file(path)
            for relative, path in processed_files.items()
            if relative.startswith("test/")
        }
        copied_test_hashes = {
            relative: sha256_file(staging_root / Path(relative))
            for relative in source_test_hashes
        }
        if source_test_hashes != copied_test_hashes:
            raise RuntimeError("The copied test membership or content changed.")

        file_records = []
        for record in records:
            item = dict(record)
            output_relative = item["output_relative_path"]
            if output_relative:
                copied_path = staging_root / Path(output_relative)
                item["output_sha256"] = sha256_file(copied_path)
            file_records.append(item)

        result = {
            "schema_version": 2,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "policy": manifest["split_policy"],
            "raw_dataset_root": str(raw_root),
            "processed_source_root": str(source_root),
            "output_root": str(output_root),
            "counts": {
                "raw_images": len(raw_files),
                "processed_source_images": len(processed_files),
                "output_images": len(processed_files),
                "active_training_images": sum(
                    not assignment[relative].startswith("quarantine/")
                    and relative.startswith("train/")
                    for relative in processed_files
                ),
                "quarantined_images": len(quarantine),
            },
            "raw_counts": split_counts(raw_files),
            "processed_source_counts": split_counts(processed_files),
            "output_counts_including_quarantine": split_counts(
                processed_files,
                assignment,
            ),
            "missing_processed_counterparts": validation["missing_processed"],
            "orphan_processed_images": validation["orphan_processed"],
            "undecodable_raw_images": invalid_raw,
            "undecodable_processed_images": invalid_processed,
            "exact_duplicate_audit": exact_source_duplicates,
            "confirmed_groups": group_records,
            "quarantined_training_members": sorted(quarantine),
            "test_membership": sorted(
                relative for relative in processed_files
                if relative.startswith("test/")
            ),
            "test_membership_preserved": True,
            "test_content_preserved": True,
            "source_data_modified": False,
            "files": file_records,
        }
        manifest_file = staging_root / "dataset_manifest.json"
        manifest_file.write_text(
            json.dumps(result, indent=2),
            encoding="utf-8",
        )
        if output_root.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing corrected dataset: {output_root}"
            )
        os.replace(str(staging_root), str(output_root))

    return result


def validate_output_dataset(source_root, output_root, manifest, raw_root):
    source_files = image_files(source_root)
    raw_files = image_files(raw_root)
    assignment, quarantine, group_records = build_assignment(
        source_files,
        manifest,
    )
    issues = []
    output_root = Path(output_root)
    expected_output = set(assignment.values())
    actual_output = {
        path.relative_to(output_root).as_posix()
        for path in output_root.rglob("*")
        if path.is_file() and path.name != "dataset_manifest.json"
    }
    if expected_output != actual_output:
        issues.append({
            "check": "output_membership",
            "expected_count": len(expected_output),
            "actual_count": len(actual_output),
            "missing": sorted(expected_output.difference(actual_output)),
            "extra": sorted(actual_output.difference(expected_output)),
        })

    mismatched_hashes = []
    for source_relative, destination_relative in assignment.items():
        source_path = source_files[source_relative]
        output_path = output_root / Path(destination_relative)
        if not output_path.is_file():
            continue
        if sha256_file(source_path) != sha256_file(output_path):
            mismatched_hashes.append(source_relative)
    if mismatched_hashes:
        issues.append({
            "check": "copied_content_hashes",
            "mismatches": mismatched_hashes,
        })

    source_test = {
        relative: sha256_file(path)
        for relative, path in source_files.items()
        if relative.startswith("test/")
    }
    output_test = {
        relative: sha256_file(output_root / Path(relative))
        for relative in expected_output
        if relative.startswith("test/")
        and (output_root / Path(relative)).is_file()
    }
    if source_test != output_test:
        issues.append({
            "check": "test_membership_and_content",
            "preserved": False,
            "source_count": len(source_test),
            "output_count": len(output_test),
        })

    manifest_path = output_root / "dataset_manifest.json"
    if not manifest_path.is_file():
        issues.append({
            "check": "dataset_manifest",
            "error": "dataset_manifest.json is missing",
        })
    else:
        with open(manifest_path, "r", encoding="utf-8") as file:
            output_manifest = json.load(file)
        if output_manifest.get("quarantined_training_members") != sorted(quarantine):
            issues.append({
                "check": "manifest_quarantine",
                "error": "Manifest quarantine members differ from review policy.",
            })
        expected_test_membership = sorted(source_test)
        if (
            output_manifest.get("test_membership") != expected_test_membership
            or output_manifest.get("test_membership_preserved") is not True
            or output_manifest.get("test_content_preserved") is not True
        ):
            issues.append({
                "check": "manifest_test_membership",
                "error": (
                    "Manifest must record test_membership as a path list and "
                    "test_membership_preserved/test_content_preserved as booleans."
                ),
            })

    raw_members = set(raw_files)
    processed_members = set(source_files)
    missing_processed = sorted(raw_members.difference(processed_members))
    orphan_processed = sorted(processed_members.difference(raw_members))
    if orphan_processed:
        issues.append({
            "check": "raw_processed_lineage",
            "orphan_processed": orphan_processed,
        })

    group_splits = []
    for group in group_records:
        active_splits = sorted({
            assignment[member].split("/", 1)[0]
            for member in group["members"]
            if not assignment[member].startswith("quarantine/")
        })
        group_splits.append({
            "id": group["id"],
            "kind": group["kind"],
            "active_splits": active_splits,
            "all_members_accounted_for": all(
                member in assignment for member in group["members"]
            ),
        })
        if len(active_splits) != 1:
            issues.append({
                "check": "reviewed_group_split",
                "group_id": group["id"],
                "active_splits": active_splits,
            })

    active_files = {
        relative: path
        for relative, path in source_files.items()
        if relative not in quarantine
    }
    active_exact = exact_duplicate_groups(
        active_files,
        lambda relative: assignment[relative].split("/", 1)[0],
    )
    cross_split_exact = [
        group for group in active_exact
        if len(group["splits"]) > 1
    ]
    if cross_split_exact:
        issues.append({
            "check": "active_exact_duplicate_leakage",
            "groups": cross_split_exact,
        })

    return {
        "valid": not issues,
        "issues": issues,
        "raw_images": len(raw_files),
        "processed_source_images": len(source_files),
        "active_images": len(active_files),
        "quarantined_images": len(quarantine),
        "raw_counts": split_counts(raw_files),
        "processed_source_counts": split_counts(source_files),
        "active_counts": split_counts(active_files),
        "test_membership_preserved": source_test == output_test,
        "test_images": len(source_test),
        "missing_processed_counterparts": missing_processed,
        "orphan_processed_images": orphan_processed,
        "quarantined_training_members": sorted(quarantine),
        "reviewed_groups": group_splits,
        "active_exact_duplicate_groups": active_exact,
        "cross_split_exact_duplicate_groups": cross_split_exact,
        "source_data_modified": False,
    }


def main():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
        manifest = json.load(file)
    result = create_corrected_split(
        SOURCE_ROOT,
        OUTPUT_ROOT,
        manifest,
        RAW_ROOT,
    )
    summary = {
        key: value
        for key, value in result.items()
        if key != "files"
    }
    summary["manifest_path"] = str(OUTPUT_ROOT / "dataset_manifest.json")
    print(json.dumps(summary, indent=2))
    print(f"\nLeakage-aware dataset created: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
