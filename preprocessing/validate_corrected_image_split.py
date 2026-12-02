import collections
import hashlib
import json
import os
import tempfile
from pathlib import Path

from plan_image_split import load_manifest
from dataset_integrity import dhash64, hamming_bytes


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_DATASET = Path(
    os.getenv(
        "STREESHIELD_IMAGE_DATASET",
        r"D:\STREESHIELD_Dataset",
    )
)
MANIFEST_PATH = Path(
    os.getenv(
        "STREESHIELD_IMAGE_SOURCE_MANIFEST",
        str(PROJECT_ROOT / "preprocessing" / "dataset_source_manifest.json"),
    )
)
REPORT_PATH = PROJECT_ROOT / "evaluation" / "corrected_image_split_validation.json"
SEED = 42


def image_files(root):
    result = {}
    for split_name in ("train", "valid", "test"):
        for class_name in ("real", "fake"):
            class_path = root / split_name / class_name
            if not class_path.exists():
                continue
            for path in sorted(class_path.iterdir()):
                if path.is_file() and path.suffix.lower() in {
                    ".jpg",
                    ".jpeg",
                    ".png",
                }:
                    relative = f"{split_name}/{class_name}/{path.name}"
                    result[relative] = path
    return result


def build_assignment(source_files, manifest):
    assignment = {}
    forced_train = {}

    for group in manifest["confirmed_near_duplicate_image_groups"]:
        for member in group["members"]:
            forced_train[member] = "train"

    for relative, path in source_files.items():
        proposed_split = forced_train.get(relative)
        if proposed_split is None:
            proposed_split = relative.split("/", 1)[0]

        rest = relative.split("/", 1)[1]
        proposed_relative = f"{proposed_split}/{rest}"
        assignment[relative] = {
            "source_relative": relative,
            "source_path": str(path),
            "proposed_relative": proposed_relative,
            "proposed_split": proposed_split,
        }

    return assignment


def sha256_assignment(assignment):
    canonical = json.dumps(
        assignment,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def split_counts(assignment, key):
    counts = collections.Counter()
    for item in assignment.values():
        split_name = item[key]
        source_relative = item["source_relative"]
        class_name = source_relative.split("/")[1]
        counts[(split_name, class_name)] += 1
    return dict(sorted(counts.items()))


def test_membership(source_files):
    return {
        relative
        for relative in source_files
        if relative.startswith("test/")
    }


def validate_assignment(source_files, assignment, manifest):
    issues = []

    if set(assignment) != set(source_files):
        issues.append(
            "Assignment source set differs from source image set."
        )

    proposed_targets = [
        item["proposed_relative"]
        for item in assignment.values()
    ]
    if len(proposed_targets) != len(set(proposed_targets)):
        issues.append(
            "A proposed target is assigned more than once."
        )

    original_test = test_membership(source_files)
    proposed_test = {
        item["source_relative"]
        for item in assignment.values()
        if item["proposed_split"] == "test"
    }
    if original_test != proposed_test:
        issues.append(
            "Existing TEST membership is not preserved exactly."
        )

    for group in manifest["confirmed_near_duplicate_image_groups"]:
        locations = {
            assignment[member]["proposed_split"]
            for member in group["members"]
            if member in assignment
        }
        if locations != {"train"}:
            issues.append(
                f"Confirmed group {group['id']} is not entirely in TRAIN."
            )
        if any(member not in assignment for member in group["members"]):
            issues.append(
                f"Confirmed group {group['id']} contains an unknown member."
            )

    for item in assignment.values():
        source_split = item["source_relative"].split("/", 1)[0]
        if source_split == "test":
            continue

    return issues


def exact_duplicate_groups_by_proposed_split(source_files, assignment):
    groups = collections.defaultdict(list)

    for relative, path in source_files.items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        proposed_split = assignment[relative]["proposed_split"]
        groups[digest].append((proposed_split, relative))

    result = []
    for digest, members in groups.items():
        if len(members) > 1:
            splits = sorted({
                split_name
                for split_name, _ in members
            })
            if len(splits) > 1:
                result.append({
                    "sha256": digest,
                    "members": [
                        relative
                        for _, relative in members
                    ],
                    "proposed_splits": splits,
                })
    return result


def unresolved_perceptual_candidates(source_files, assignment):
    records = []
    for relative, path in source_files.items():
        try:
            records.append((
                relative,
                assignment[relative]["proposed_split"],
                dhash64(path),
            ))
        except Exception:
            continue

    candidates = []
    for index, (left_relative, left_split, left_hash) in enumerate(records):
        for right_relative, right_split, right_hash in records[index + 1:]:
            distance = hamming_bytes(left_hash, right_hash)
            if distance <= 5:
                if left_split != right_split:
                    candidates.append({
                        "distance": distance,
                        "left": left_relative,
                        "right": right_relative,
                        "left_proposed_split": left_split,
                        "right_proposed_split": right_split,
                    })
    return candidates


def simulate_apply(assignment):
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)

        for item in assignment.values():
            destination = root / item["proposed_relative"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.exists():
                raise RuntimeError(
                    f"Refusing overwrite during dry run: {destination}"
                )
            destination.write_bytes(b"dry-run")

        files = sorted(
            str(path.relative_to(root))
            for path in root.glob("**/*")
            if path.is_file()
        )

        return files


def main():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
        manifest = json.load(file)

    source_files = image_files(IMAGE_DATASET)
    assignment = build_assignment(source_files, manifest)
    issues = validate_assignment(source_files, assignment, manifest)
    cross_split_exact_duplicates = (
        exact_duplicate_groups_by_proposed_split(
            source_files,
            assignment,
        )
    )
    unresolved_candidates = (
        unresolved_perceptual_candidates(
            source_files,
            assignment,
        )
    )
    if cross_split_exact_duplicates:
        issues.append(
            "Other exact duplicate groups cross proposed splits."
        )

    before = split_counts(
        {
            relative: {
                "source_relative": relative,
                "source_path": str(path),
                "proposed_split": relative.split("/", 1)[0],
            }
            for relative, path in source_files.items()
        },
        "proposed_split",
    )
    after = split_counts(assignment, "proposed_split")

    first_assignment_hash = sha256_assignment(assignment)
    first_files = simulate_apply(assignment)
    second_assignment_hash = sha256_assignment(build_assignment(
        source_files,
        manifest,
    ))
    second_files = simulate_apply(build_assignment(
        source_files,
        manifest,
    ))

    report = {
        "fixed_seed": SEED,
        "source_image_count": len(source_files),
        "assigned_image_count": len(assignment),
        "exactly_once": (
            len(source_files) == len(assignment)
            and len(set(
                item["source_relative"]
                for item in assignment.values()
            )) == len(source_files)
        ),
        "before_counts": {
            f"{split_name}/{class_name}": count
            for (split_name, class_name), count in before.items()
        },
        "after_counts": {
            f"{split_name}/{class_name}": count
            for (split_name, class_name), count in after.items()
        },
        "test_membership_preserved": (
            test_membership(source_files)
            == {
                item["source_relative"]
                for item in assignment.values()
                if item["proposed_split"] == "test"
            }
        ),
        "confirmed_groups": [
            {
                "group_id": group["id"],
                "members": group["members"],
                "proposed_splits": sorted({
                    assignment[member]["proposed_split"]
                    for member in group["members"]
                }),
            }
            for group in manifest["confirmed_near_duplicate_image_groups"]
        ],
        "other_exact_cross_split_duplicate_groups":
            cross_split_exact_duplicates,
        "unresolved_cross_split_perceptual_candidate_count":
            len(unresolved_candidates),
        "issues": issues,
        "deterministic_assignment_hash_first": first_assignment_hash,
        "deterministic_assignment_hash_second": second_assignment_hash,
        "deterministic": (
            first_assignment_hash == second_assignment_hash
            and first_files == second_files
        ),
        "dry_run_overwrite_detected": False,
        "dataset_modified": False,
    }

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print(json.dumps(report, indent=4))
    print(f"\nValidation report saved to: {REPORT_PATH}")

    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    from validate_leakage_aware_image_dataset import main as validate_output

    validate_output()
