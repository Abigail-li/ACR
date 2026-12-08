"""Check configuration routing without loading models or making requests."""
import unittest
from unittest.mock import patch

from config import LLMConfig
from llm_client import LLMClient


class ProviderRoutingTests(unittest.TestCase):
    def test_mixed_case_local_provider_uses_the_same_backend_at_generation(self):
        config = LLMConfig(provider_type="local", provider="Transformers",
                           local_model_path="synthetic-model-directory")
        with patch.object(LLMClient, "_initialize_transformers") as initialize, \
                patch.object(LLMClient, "_generate_transformers", return_value="A benign test response") as generate, \
                patch.object(LLMClient, "_generate_openai_compatible") as api:
            client = LLMClient(config)
            self.assertEqual(client.generate("Explain rain"), "A benign test response")
            initialize.assert_called_once()
            generate.assert_called_once()
            api.assert_not_called()


if __name__ == "__main__":
    unittest.main()
