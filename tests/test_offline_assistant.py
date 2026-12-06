import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSISTANT_DIR = PROJECT_ROOT / "ai_assistant"
if str(ASSISTANT_DIR) not in sys.path:
    sys.path.insert(0, str(ASSISTANT_DIR))

from chat_interface import offline_assistant_answer


class OfflineAssistantTests(unittest.TestCase):
    def test_explains_uncalibrated_model_scores(self):
        answer = offline_assistant_answer("What does the model score mean?")
        self.assertIn("uncalibrated", answer)
        self.assertIn("not a calibrated probability", answer)

    def test_video_answer_reports_experimental_limitations(self):
        answer = offline_assistant_answer("How does the video model work?")
        self.assertIn("experimental", answer)
        self.assertIn("47% ROC-AUC", answer)

    def test_detection_context_is_reported_as_model_output(self):
        answer = offline_assistant_answer(
            "Explain this",
            "FAKE, 72% uncalibrated score",
        )
        self.assertIn("FAKE", answer)
        self.assertIn("not proof", answer)


if __name__ == "__main__":
    unittest.main()
