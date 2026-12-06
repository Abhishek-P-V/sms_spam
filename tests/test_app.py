"""UI behavior tests using Streamlit's AppTest framework."""

from __future__ import annotations

import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


class StreamlitAppTests(unittest.TestCase):
    def test_initial_load_renders_without_exception(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        self.assertFalse(at.exception)
        self.assertEqual(at.title[0].value, "Message trust checker")
        self.assertEqual(len(at.text_area), 1)

    def test_checking_scam_message_displays_high_risk_verdict(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.text_area(key="message_input").set_value(
            "URGENT: Your SBI bank account will be blocked today! Update your PAN and KYC "
            "immediately at http://bit.ly/sbi-kyc-now"
        ).run()
        at.button(key="check_btn").click().run()

        self.assertFalse(at.exception)
        self.assertTrue(len(at.error) >= 1)
        self.assertTrue(len(at.metric) >= 3)
        trust_val = at.metric[0].value
        self.assertIn("/ 100", trust_val)

    def test_checking_legitimate_message_displays_success_verdict(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.text_area(key="message_input").set_value(
            "Hi Mom, I landed safely at the airport and am taking a cab home now."
        ).run()
        at.button(key="check_btn").click().run()

        self.assertFalse(at.exception)
        self.assertTrue(len(at.success) >= 1)

    def test_empty_submit_shows_warning_not_crash(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.button(key="check_btn").click().run()

        self.assertFalse(at.exception)
        self.assertTrue(len(at.warning) >= 1)

    def test_clear_button_resets_input_and_result(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=10).run()
        at.text_area(key="message_input").set_value(
            "Congratulations! You won a mega lottery prize!"
        ).run()
        at.button(key="check_btn").click().run()
        self.assertTrue(len(at.error) >= 1)

        at.button(key="clear_btn").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.text_area(key="message_input").value, "")
        self.assertEqual(len(at.error), 0)


if __name__ == "__main__":
    unittest.main()
