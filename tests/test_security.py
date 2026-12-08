from __future__ import annotations

import traceback
import unittest
from unittest.mock import Mock

from config import LLMConfig
from llm_client import LLMClient
from security import safe_error_message


class SyntheticProviderError(Exception):
    status_code = 401


class SecurityTests(unittest.TestCase):
    def test_configuration_repr_omits_api_key(self) -> None:
        config = LLMConfig(api_key="synthetic-test-credential")
        self.assertNotIn("synthetic-test-credential", repr(config))
        self.assertNotIn("api_key=", repr(config))

    def test_error_summary_keeps_type_and_status_without_message(self) -> None:
        class UnprintableError(Exception):
            status_code = 429

            def __str__(self) -> str:
                raise AssertionError("Provider messages must not be inspected")

        self.assertEqual(
            safe_error_message(UnprintableError()),
            "UnprintableError (HTTP 429)",
        )

    def test_generation_error_does_not_expose_provider_message_or_chain(self) -> None:
        client = LLMClient.__new__(LLMClient)
        client.config = LLMConfig(api_key="synthetic-test-credential", max_retries=1)
        client._generate_openai_compatible = Mock(
            side_effect=SyntheticProviderError("synthetic-test-credential and private response")
        )
        try:
            client.generate("A benign test input")
        except RuntimeError as error:
            rendered = traceback.format_exc()
            self.assertIn("SyntheticProviderError (HTTP 401)", str(error))
            self.assertNotIn("synthetic-test-credential", rendered)
            self.assertNotIn("private response", rendered)
            self.assertTrue(error.__suppress_context__)
        else:
            self.fail("Expected a sanitized generation error")

    def test_invalid_json_does_not_echo_model_output(self) -> None:
        client = LLMClient.__new__(LLMClient)
        client.generate = Mock(return_value="synthetic-private-model-output")
        try:
            client.generate_json("A benign test input")
        except ValueError:
            self.assertNotIn("synthetic-private-model-output", traceback.format_exc())
        else:
            self.fail("Expected a JSON validation error")


if __name__ == "__main__":
    unittest.main()
