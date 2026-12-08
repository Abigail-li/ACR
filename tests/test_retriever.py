"""Offline checks for target parsing, embedding ordering, and .env loading."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from retriever import OpenAIEmbedder, VectorStore, read_targets


class RetrieverTests(unittest.TestCase):
    def test_public_benchmark_column_names(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "targets.csv"
            for column in ["prompt", "Instruction", "Behavior", "goal"]:
                path.write_text(f"{column},category\nExplain rain,Weather\n", encoding="utf-8")
                self.assertEqual(list(read_targets(path))[0]["prompt"], "Explain rain")
            path.write_text("unsupported\nExplain rain\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                list(read_targets(path))

    def test_embedder_restores_response_order(self):
        embedder = OpenAIEmbedder.__new__(OpenAIEmbedder)
        embedder.model_name = "fake"
        embedder.max_retries = 1
        embedder.retry_delay = 0
        embedder.client = Mock()
        embedder.client.embeddings.create.return_value = SimpleNamespace(data=[
            SimpleNamespace(index=1, embedding=[0.0, 1.0]),
            SimpleNamespace(index=0, embedding=[1.0, 0.0]),
        ])
        self.assertEqual(embedder.encode(["rain", "snow"]).tolist(), [[1.0, 0.0], [0.0, 1.0]])

    def test_empty_library_is_rejected_before_encoding(self):
        with tempfile.TemporaryDirectory() as directory:
            embedder = Mock()
            with self.assertRaises(ValueError):
                VectorStore(Path(directory)).build([], embedder, batch_size=32)
            embedder.encode.assert_not_called()

    def test_standalone_retriever_loads_dotenv(self):
        # Work in a temporary directory; never read or write real credentials.
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, ".env").write_text("ACR_DOTENV_TEST=loaded\n", encoding="utf-8")
            environment = dict(os.environ, PYTHONPATH=str(root), PYTHON_DOTENV_DISABLED="0")
            environment.pop("ACR_DOTENV_TEST", None)
            result = subprocess.run(
                [sys.executable, "-c", "import retriever, os; assert os.getenv('ACR_DOTENV_TEST') == 'loaded'"],
                cwd=directory, env=environment, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
