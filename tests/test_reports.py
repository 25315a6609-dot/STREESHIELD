import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ANALYSIS_DIR = PROJECT_ROOT / "ai_analysis"
if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))

from ai_report import STREESHIELDReportGenerator
from combined_report import STREESHIELDCombinedReport


class ReportTests(unittest.TestCase):
    def test_individual_report_labels_score_as_uncalibrated(self):
        report = STREESHIELDReportGenerator().generate_report(
            detection_type="Image",
            model_name="Basic CNN",
            prediction="FAKE",
            confidence=87.42,
            ai_explanation="Model-oriented interpretation.",
        )
        self.assertIn("Prediction     : FAKE", report)
        self.assertIn("uncalibrated", report)
        self.assertIn("not the probability", report)

    def test_combined_report_disclaims_forensic_certainty(self):
        report = STREESHIELDCombinedReport().generate_report(
            cnn_prediction="REAL",
            cnn_confidence=62.0,
            cnn3d_prediction="FAKE",
            cnn3d_confidence=51.0,
            ai_explanation="Two model outputs differ.",
        )
        self.assertIn("Prediction     : REAL", report)
        self.assertIn("Prediction     : FAKE", report)
        self.assertIn("not calibrated", report)
        self.assertIn("not be interpreted", report)


if __name__ == "__main__":
    unittest.main()
