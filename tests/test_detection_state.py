import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1] / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from detection_state import clear_detection_results


class DetectionStateTests(unittest.TestCase):
    def test_new_upload_clears_all_previous_detection_results(self):
        session_state = {
            "last_detection": {"media_type": "Image"},
            "image_detection": {"prediction": "FAKE"},
            "video_detection": {"prediction": "REAL"},
            "pending_image_upload": "old-image",
            "pending_video_upload": "old-video",
        }

        clear_detection_results(session_state)

        self.assertEqual(
            session_state,
            {
                "last_detection": None,
                "image_detection": None,
                "video_detection": None,
                "pending_image_upload": None,
                "pending_video_upload": None,
            },
        )


if __name__ == "__main__":
    unittest.main()
