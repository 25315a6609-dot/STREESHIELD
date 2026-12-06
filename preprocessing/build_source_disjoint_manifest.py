import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_ROOT = Path(
    os.getenv("STREESHIELD_SOURCE_DISJOINT_IMAGE_ROOT", r"D:\STREESHIELD_Dataset")
)
VIDEO_ROOT = Path(
    os.getenv(
        "STREESHIELD_SOURCE_DISJOINT_VIDEO_ROOT",
        r"D:\STREESHIELD_VideoDataset",
    )
)
OUTPUT_JSON = PROJECT_ROOT / "evaluation" / "source_disjoint_evaluation_manifest.json"
SOURCE_MANIFEST = PROJECT_ROOT / "preprocessing" / "dataset_source_manifest.json"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_inventory(root):
    inventory = []
    if not root.exists():
        return inventory
    for split in ("train", "valid", "test"):
        for label in ("real", "fake"):
            split_dir = root / split / label
            if not split_dir.is_dir():
                continue
            for path in sorted(split_dir.glob("*")):
                if path.is_file():
                    inventory.append(
                        {
                            "relative_path": f"{split}/{label}/{path.name}",
                            "sha256": sha256_file(path),
                            "split": split,
                            "label": label,
                            "source_identity": "unknown",
                        }
                    )
    return inventory


def exact_duplicate_groups(inventory):
    groups = {}
    for item in inventory:
        groups.setdefault(item["sha256"], []).append(item["relative_path"])
    return [
        {"sha256": digest, "members": members}
        for digest, members in sorted(groups.items())
        if len(members) > 1
    ]


def video_source_groups(root):
    original = root / "original"
    groups = []
    if not original.is_dir():
        return groups
    for label in ("real", "fake"):
        label_dir = original / label
        if not label_dir.is_dir():
            continue
        for path in sorted(label_dir.iterdir()):
            if not path.is_file():
                continue
            source_identity = path.stem
            if "_" in source_identity and label == "fake":
                source_identity = "pair:" + source_identity
            groups.append(
                {
                    "label": label,
                    "file": path.name,
                    "source_identity": source_identity,
                    "sha256": sha256_file(path),
                    "identity_status": "filename-derived_pair_only",
                }
            )
    return groups


def build_manifest():
    images = image_inventory(IMAGE_ROOT)
    videos = video_source_groups(VIDEO_ROOT)
    source_manifest_hash = None
    if SOURCE_MANIFEST.is_file():
        source_manifest_hash = sha256_file(SOURCE_MANIFEST)

    manifest = {
        "schema_version": 1,
        "dataset_id": "streesheild-source-disjoint-evaluation-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "infrastructure_ready_identity_validation_incomplete",
        "historical_splits_preserved": True,
        "source_disjoint_claim": False,
        "source_disjoint_claim_reason": (
            "Person identity and capture provenance are unavailable. "
            "No fully source-independent benchmark can be claimed."
        ),
        "image_root": str(IMAGE_ROOT),
        "video_root": str(VIDEO_ROOT),
        "source_manifest": str(SOURCE_MANIFEST),
        "source_manifest_sha256": source_manifest_hash,
        "image": {
            "count": len(images),
            "source_identity_status": "unknown",
            "exact_duplicate_groups": exact_duplicate_groups(images),
            "members": images,
        },
        "video": {
            "count": len(videos),
            "source_identity_status": "filename-derived_pair_only",
            "groups": videos,
        },
        "new_split_created": False,
        "missing_requirements": [
            "Verified person or capture source identity",
            "Documented source-to-file lineage",
            "Independent source-disjoint test membership",
        ],
    }
    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_JSON.open("w", encoding="utf-8") as output:
        json.dump(manifest, output, indent=2)
        output.write("\n")
    return manifest


def validate_manifest(manifest):
    if manifest["historical_splits_preserved"] is not True:
        raise ValueError("Historical split preservation must remain true.")
    if manifest["source_disjoint_claim"] is not False:
        raise ValueError("Cannot claim source independence without verified provenance.")


def main():
    manifest = build_manifest()
    validate_manifest(manifest)
    print(f"Source-disjoint evaluation manifest written: {OUTPUT_JSON}")
    print("Status:", manifest["status"])


if __name__ == "__main__":
    main()
