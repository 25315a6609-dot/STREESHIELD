import json
from datetime import datetime, timezone
from pathlib import Path

from build_leakage_aware_image_dataset import (
    MANIFEST_PATH,
    OUTPUT_ROOT,
    RAW_ROOT,
    SOURCE_ROOT,
    validate_output_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "corrected_image_split_validation.json"
)


def main():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as file:
        manifest = json.load(file)
    report = validate_output_dataset(
        SOURCE_ROOT,
        OUTPUT_ROOT,
        manifest,
        RAW_ROOT,
    )
    report["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
    report["raw_dataset_root"] = str(RAW_ROOT)
    report["processed_source_root"] = str(SOURCE_ROOT)
    report["output_root"] = str(OUTPUT_ROOT)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print(json.dumps(report, indent=2))
    print(f"\nValidation report saved to: {REPORT_PATH}")
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
