import json
from pathlib import Path

from build_leakage_aware_image_dataset import (
    MANIFEST_PATH,
    OUTPUT_ROOT,
    SOURCE_ROOT,
    build_assignment,
    image_files,
    split_counts,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "evaluation" / "corrected_image_split_plan.json"


def load_manifest(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def build_plan(manifest, files):
    assignment, quarantine, groups = build_assignment(files, manifest)
    active_files = {
        relative: path
        for relative, path in files.items()
        if relative not in quarantine
    }
    return {
        "policy": manifest["split_policy"],
        "source_processed_counts": split_counts(files),
        "active_counts": split_counts(active_files),
        "counts_including_quarantine": split_counts(files, assignment),
        "confirmed_groups": [
            {
                "group_id": group["id"],
                "members": group["members"],
                "kind": group["kind"],
                "active_split": next(
                    assignment[member].split("/", 1)[0]
                    for member in group["members"]
                    if not assignment[member].startswith("quarantine/")
                ),
            }
            for group in groups
        ],
        "quarantined_training_members": sorted(quarantine),
        "test_membership_preserved": {
            relative for relative in files if relative.startswith("test/")
        } == {
            relative for relative, target in assignment.items()
            if target.startswith("test/")
        },
        "output_root": str(OUTPUT_ROOT),
        "test_evaluation_policy": (
            "Do not rerun this previously observed test set for final claims."
        ),
    }


def main():
    manifest = load_manifest(MANIFEST_PATH)
    files = image_files(SOURCE_ROOT)
    plan = build_plan(manifest, files)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        json.dump(plan, file, indent=2)

    print(json.dumps(plan, indent=2))
    print(f"\nPlan saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
