import sys
import os
import unittest
from unittest.mock import MagicMock, patch

CURRENT_FOLDER = os.path.dirname(os.path.abspath(__file__))
if CURRENT_FOLDER not in sys.path:
    sys.path.insert(0, CURRENT_FOLDER)

from openai_assistant import (
    AssistantConfigurationError,
    AssistantRequestError,
    MAX_RETRIES,
    OpenAIError,
    OpenAISTREESHIELDAssistant,
    REQUEST_TIMEOUT_SECONDS,
)


class OpenAISTREESHIELDAssistantTests(unittest.TestCase):

    def test_missing_api_key_is_rejected(self):

        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(AssistantConfigurationError, "OPENAI_API_KEY"):
                OpenAISTREESHIELDAssistant()

    @patch("openai_assistant.OpenAI")
    def test_api_exception_is_not_silently_hidden(self, openai_class):

        openai_class.return_value.responses.create.side_effect = OpenAIError(
            "simulated API failure"
        )

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            assistant = OpenAISTREESHIELDAssistant()

        with self.assertRaisesRegex(AssistantRequestError, "OpenAI request failed"):
            try:
                assistant.ask("Why was this classified?")
            except AssistantRequestError as error:
                self.assertNotIn("simulated API failure", str(error))
                raise

    @patch("openai_assistant.OpenAI")
    def test_client_has_bounded_timeout_and_retry_policy(self, openai_class):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            OpenAISTREESHIELDAssistant()

        openai_class.assert_called_once_with(
            api_key="test-key",
            timeout=REQUEST_TIMEOUT_SECONDS,
            max_retries=MAX_RETRIES,
        )

    def test_missing_optional_package_is_reported(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            with patch("openai_assistant.OpenAI", None):
                with self.assertRaisesRegex(
                    AssistantConfigurationError,
                    "optional OpenAI package",
                ):
                    OpenAISTREESHIELDAssistant()

    @patch("openai_assistant.OpenAI")
    def test_empty_question_is_rejected(self, openai_class):

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            assistant = OpenAISTREESHIELDAssistant()

        with self.assertRaises(ValueError):
            assistant.ask("   ")

        openai_class.return_value.responses.create.assert_not_called()

    @patch("openai_assistant.OpenAI")
    def test_detection_context_is_sent_with_question(self, openai_class):

        response = MagicMock()
        response.output_text = "Test answer"
        openai_class.return_value.responses.create.return_value = response

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            assistant = OpenAISTREESHIELDAssistant()

        answer = assistant.ask(
            "Why was this classified?",
            detection_context=(
                "Prediction: FAKE\n"
                "Uncalibrated model score: 50.12%"
            ),
        )

        self.assertEqual(answer, "Test answer")

        call = openai_class.return_value.responses.create.call_args
        input_text = call.kwargs["input"]

        self.assertIn("Detection context supplied by STREESHIELD", input_text)
        self.assertIn("Prediction: FAKE", input_text)
        self.assertIn("User question:", input_text)
        self.assertIn("Why was this classified?", input_text)

    @patch("openai_assistant.OpenAI")
    def test_plain_question_remains_supported(self, openai_class):

        response = MagicMock()
        response.output_text = "CNN answer"
        openai_class.return_value.responses.create.return_value = response

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            assistant = OpenAISTREESHIELDAssistant()

        answer = assistant.ask("What is a CNN?")

        self.assertEqual(answer, "CNN answer")
        call = openai_class.return_value.responses.create.call_args
        self.assertEqual(call.kwargs["input"], "What is a CNN?")

    @patch("openai_assistant.OpenAI")
    def test_malformed_response_is_rejected(self, openai_class):
        openai_class.return_value.responses.create.return_value = object()

        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            assistant = OpenAISTREESHIELDAssistant()

        with self.assertRaisesRegex(
            AssistantRequestError,
            "did not contain text",
        ):
            assistant.ask("What happened?")

    @patch("openai_assistant.OpenAI")
    def test_instructions_reflect_candidate_and_test_limitations(
        self,
        openai_class,
    ):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            assistant = OpenAISTREESHIELDAssistant()

        self.assertIn("68.09%", assistant.instructions)
        self.assertIn("not independent", assistant.instructions)
        self.assertNotIn("No corrected image model has been trained yet", assistant.instructions)


if __name__ == "__main__":
    unittest.main()
