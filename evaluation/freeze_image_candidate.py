import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT_ROOT / "models" / "basic_cnn_leakage_aware_candidate.keras"
DEFAULT_VALIDATION = PROJECT_ROOT / "evaluation" / "image_candidate_validation.json"
DEFAULT_BASELINE = PROJECT_ROOT / "evaluation" / "image_baseline_validation.json"
DEFAULT_METADATA = (
    PROJECT_ROOT
    / "training"
    / "image_leakage_aware_candidate_metadata.json"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "evaluation" / "frozen_image_candidate.json"


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def build_freeze_record(model_path, validation_path, baseline_path, metadata_path):
    for path in (model_path, validation_path, baseline_path, metadata_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required candidate evidence not found: {path}")

    validation = read_json(validation_path)
    baseline = read_json(baseline_path)
    metadata = read_json(metadata_path)

    model_hash = sha256_file(model_path)
    if model_hash != validation.get("model_sha256"):
        raise ValueError("Candidate model hash does not match its validation report.")
    if Path(validation.get("model_path", "")).resolve() != model_path.resolve():
        raise ValueError("Validation report refers to a different candidate model.")
    if Path(metadata.get("model_path", "")).resolve() != model_path.resolve():
        raise ValueError("Training metadata refers to a different candidate model.")
    if metadata.get("augmentation") != "horizontal_flip":
        raise ValueError("The selected candidate is not the horizontal-flip model.")
    if metadata.get("evaluation_status") != "training_only_no_test_evaluation":
        raise ValueError("Candidate metadata does not confirm validation-only use.")
    if validation.get("evaluation_status") != (
        "validation_only_used_for_checkpoint_selection_not_independent"
    ):
        raise ValueError("Candidate validation report has an unexpected status.")
    if validation.get("dataset_manifest_sha256") != baseline.get(
        "dataset_manifest_sha256"
    ):
        raise ValueError("Candidate and baseline used different dataset manifests.")
    if validation.get("sample_count") != baseline.get("sample_count"):
        raise ValueError("Candidate and baseline used different validation sizes.")
    if validation.get("threshold") != 0.5 or baseline.get("threshold") != 0.5:
        raise ValueError("Candidate selection requires the fixed 0.5 threshold.")

    candidate_metrics = validation["metrics"]
    baseline_metrics = baseline["metrics"]
    candidate_macro_f1 = candidate_metrics["macro_average"]["f1_score"]
    baseline_macro_f1 = baseline_metrics["macro_average"]["f1_score"]
    if not (
        candidate_metrics["accuracy"] > baseline_metrics["accuracy"]
        and candidate_macro_f1 > baseline_macro_f1
        and candidate_metrics["roc_auc"] > baseline_metrics["roc_auc"]
    ):
        raise ValueError(
            "Validation evidence does not justify freezing this candidate."
        )

    relative_model_path = model_path.resolve().relative_to(PROJECT_ROOT)
    relative_validation_path = validation_path.resolve().relative_to(PROJECT_ROOT)
    relative_baseline_path = baseline_path.resolve().relative_to(PROJECT_ROOT)
    relative_metadata_path = metadata_path.resolve().relative_to(PROJECT_ROOT)
    return {
        "status": "frozen_for_one_time_preserved_test_evaluation_not_promoted",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": relative_model_path.as_posix(),
        "model_sha256": model_hash,
        "dataset_root": validation["dataset_root"],
        "dataset_manifest_sha256": validation["dataset_manifest_sha256"],
        "validation_report_path": relative_validation_path.as_posix(),
        "validation_report_sha256": sha256_file(validation_path),
        "baseline_report_path": relative_baseline_path.as_posix(),
        "baseline_report_sha256": sha256_file(baseline_path),
        "training_metadata_path": relative_metadata_path.as_posix(),
        "training_metadata_sha256": sha256_file(metadata_path),
        "selection_rule": (
            "Freeze only if accuracy, macro-F1, and ROC-AUC all exceed "
            "the matching no-augmentation baseline on the same validation split."
        ),
        "validation_comparison": {
            "threshold": 0.5,
            "sample_count": validation["sample_count"],
            "candidate_accuracy": candidate_metrics["accuracy"],
            "baseline_accuracy": baseline_metrics["accuracy"],
            "candidate_macro_f1": candidate_macro_f1,
            "baseline_macro_f1": baseline_macro_f1,
            "candidate_roc_auc": candidate_metrics["roc_auc"],
            "baseline_roc_auc": baseline_metrics["roc_auc"],
        },
        "promotion_status": "not_promoted",
        "source_identity_independence_established": False,
    }


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Freeze the validation winner for one controlled, non-independent "
            "preserved-test evaluation."
        )
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--validation", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite frozen-candidate record: {args.output}")
    record = build_freeze_record(
        args.model,
        args.validation,
        args.baseline,
        args.metadata,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
        file.write("\n")
    print(json.dumps(record, indent=2))
    print(f"\nFrozen-candidate record saved to: {args.output}")


if __name__ == "__main__":
    main()
