import os
import sys
import unittest


APP_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "app",
)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from ui_theme import build_info_card_html


class UiThemeTests(unittest.TestCase):
    def test_escapes_user_controlled_html_text(self):
        rendered_card = build_info_card_html(
            "File",
            '<img src=x onerror="alert(1)">',
        )

        self.assertEqual(
            rendered_card.count("<img"),
            0,
        )
        self.assertIn(
            "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;",
            rendered_card,
        )


if __name__ == "__main__":
    unittest.main()
