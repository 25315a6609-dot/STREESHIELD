import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = Path(
    os.getenv(
        "STREESHIELD_IMAGE_PROCESSED_DATASET",
        r"D:\STREESHIELD_Dataset\processed",
    )
)
OUTPUT_ROOT = Path(
    os.getenv(
        "STREESHIELD_IMAGE_CORRECTED_SPLIT_OUTPUT",
        r"D:\STREESHIELD_Dataset\processed_leakage_aware",
    )
)
MANIFEST_PATH = Path(
    os.getenv(
        "STREESHIELD_IMAGE_SOURCE_MANIFEST",
        str(PROJECT_ROOT / "preprocessing" / "dataset_source_manifest.json"),
    )
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "valid", "test")
CLASSES = ("real", "fake")


def image_files(source_root):
    files = {}
    for split_name in SPLITS:
        for class_name in CLASSES:
            class_path = source_root / split_name / class_name
            if not class_path.is_dir():
                raise FileNotFoundError(
                    f"Missing processed image directory: {class_path}"
                )
            for path in sorted(class_path.iterdir()):
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                    relative = f"{split_name}/{class_name}/{path.name}"
                    files[relative] = path
    if not files:
        raise ValueError(f"No processed images found under: {source_root}")
    return files


def build_assignment(files, manifest):
    if manifest.get("schema_version", 1) >= 2:
        raise RuntimeError(
            "The original corrected-split policy is superseded. "
            "Use build_leakage_aware_image_dataset.py."
        )
    forced_train = set()
    for group in manifest["confirmed_near_duplicate_image_groups"]:
        members = set(group["members"])
        missing = members.difference(files)
        if missing:
            raise FileNotFoundError(
                f"Near-duplicate group {group['id']} has missing processed files: "
                f"{', '.join(sorted(missing))}"
            )
        if any(member.startswith("test/") for member in members):
            raise ValueError(
                f"Near-duplicate group {group['id']} includes the held-out test set."
            )
        forced_train.update(members)

    assignment = {}
    for relative in sorted(files):
        _, class_name, filename = relative.split("/", 2)
        split_name = "train" if relative in forced_train else relative.split("/", 1)[0]
        assignment[relative] = f"{split_name}/{class_name}/{filename}"

    if len(set(assignment.values())) != len(assignment):
        raise ValueError("Corrected split would assign an image more than once.")

    original_test = {path for path in files if path.startswith("test/")}
    corrected_test = {
        source
        for source, destination in assignment.items()
        if destination.startswith("test/")
    }
    if original_test != corrected_test:
        raise ValueError("Corrected split does not preserve test membership.")

    return assignment


def create_corrected_split(source_root, output_root, manifest):
    source_root = Path(source_root).resolve()
    output_root = Path(output_root).resolve()
    if output_root == source_root or source_root in output_root.parents:
        raise ValueError("Corrected output must not be inside the source dataset.")
    if output_root.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing corrected dataset: {output_root}"
        )

    files = image_files(source_root)
    assignment = build_assignment(files, manifest)
    output_root.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(
        prefix="streesheild-image-split-",
        dir=str(output_root.parent),
    ) as temporary_directory:
        staging_root = Path(temporary_directory) / "dataset"
        for source_relative, destination_relative in assignment.items():
            destination = staging_root / Path(destination_relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(files[source_relative], destination)

        staged_files = [
            path
            for path in staging_root.rglob("*")
            if path.is_file()
        ]
        if len(staged_files) != len(files):
            raise RuntimeError(
                f"Copied {len(staged_files)} images; expected {len(files)}."
            )

        if output_root.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing corrected dataset: {output_root}"
            )
        os.replace(str(staging_root), str(output_root))

    counts = Counter(
        destination.split("/", 2)[0] + "/" + destination.split("/", 2)[1]
        for destination in assignment.values()
    )
    return {
        "source_images": len(files),
        "copied_images": len(assignment),
        "counts": dict(sorted(counts.items())),
        "output_root": str(output_root),
    }


def main():
    from build_leakage_aware_image_dataset import main as build_leakage_aware

    build_leakage_aware()


if __name__ == "__main__":
    main()
