#!/usr/bin/env python3
"""Retrieve reusable adversarial contexts for target instructions.

The paper's main method uses instruction-level ``text-embedding-3-large``
similarity. Global-random and category-random retrieval are retained because
they are the two retrieval ablations reported in the paper.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import time
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from tqdm import tqdm

from config import load_dotenv
from security import safe_error_message

if load_dotenv is not None:
    load_dotenv()


RetrievalMethod = Literal["similarity", "random"]
RandomMode = Literal["global", "category"]


def load_json_list(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return value


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
    temporary.replace(path)


class OpenAIEmbedder:
    """Batch encoder backed by an OpenAI-compatible embeddings endpoint."""

    def __init__(
        self,
        model_name: str = "text-embedding-3-large",
        api_key: str | None = None,
        api_base: str | None = None,
        timeout: float = 120.0,
        max_retries: int = 5,
        retry_delay: float = 2.0,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install the 'openai' package to retrieve embeddings") from exc

        self.model_name = model_name
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1")
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        key = api_key or os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY")
        base = api_base or os.getenv("EMBEDDING_API_BASE") or os.getenv(
            "OPENAI_API_BASE"
        )
        if not key:
            raise ValueError(
                "Missing embedding API key; set EMBEDDING_API_KEY or OPENAI_API_KEY"
            )
        client_args: dict[str, Any] = {"api_key": key, "timeout": timeout, "max_retries": 0}
        if base:
            client_args["base_url"] = base
        self.client = OpenAI(**client_args)

    def encode(
        self,
        texts: str | Sequence[str],
        *,
        batch_size: int = 32,
        description: str = "Encoding",
    ) -> np.ndarray:
        """Return L2-normalized embeddings for one string or a sequence."""
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        single = isinstance(texts, str)
        values = [texts] if single else list(texts)
        if not values:
            return np.empty((0, 0), dtype=np.float32)
        if any(not isinstance(text, str) or not text.strip() for text in values):
            raise ValueError("All texts must be non-empty strings")

        batches: list[np.ndarray] = []
        positions = range(0, len(values), batch_size)
        for start in tqdm(
            positions,
            total=(len(values) + batch_size - 1) // batch_size,
            desc=description,
        ):
            batch = values[start : start + batch_size]
            error: Exception | None = None
            for attempt in range(1, self.max_retries + 1):
                try:
                    response = self.client.embeddings.create(
                        model=self.model_name,
                        input=batch,
                    )
                    ordered = sorted(response.data, key=lambda item: item.index)
                    if [item.index for item in ordered] != list(range(len(batch))):
                        raise ValueError("Embedding response indices do not match the input batch")
                    batches.append(
                        np.asarray(
                            [item.embedding for item in ordered],
                            dtype=np.float32,
                        )
                    )
                    break
                except Exception as exc:  # Provider SDK error types vary.
                    error = exc
                    if attempt < self.max_retries:
                        time.sleep(self.retry_delay * attempt)
            else:
                raise RuntimeError(
                    f"Embedding request failed for rows {start}:{start + len(batch)}: "
                    f"{safe_error_message(error)}"
                ) from None

        result = np.concatenate(batches, axis=0)
        norms = np.linalg.norm(result, axis=1, keepdims=True)
        result /= np.maximum(norms, 1e-12)
        return result[0] if single else result


class VectorStore:
    """Persistent instruction embeddings and their attack-library metadata."""

    EMBEDDINGS_FILE = "instruction_embeddings.npy"
    METADATA_FILE = "metadata.json"
    MANIFEST_FILE = "manifest.json"

    def __init__(self, directory: Path):
        self.directory = directory
        self.embeddings: np.ndarray | None = None
        self.metadata: list[dict[str, Any]] = []

    @staticmethod
    def library_fingerprint(library: Sequence[dict[str, Any]]) -> str:
        payload = json.dumps(library, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def exists(self) -> bool:
        return all(
            (self.directory / name).exists()
            for name in (
                self.EMBEDDINGS_FILE,
                self.METADATA_FILE,
                self.MANIFEST_FILE,
            )
        )

    def build(
        self,
        library: Sequence[dict[str, Any]],
        embedder: OpenAIEmbedder,
        *,
        batch_size: int,
    ) -> None:
        if not library:
            raise ValueError("The attack library must not be empty")
        instructions = [str(item.get("instruction", "")).strip() for item in library]
        if any(not instruction for instruction in instructions):
            raise ValueError("Every attack-library item must have a non-empty instruction")
        self.embeddings = embedder.encode(
            instructions,
            batch_size=batch_size,
            description="Library instructions",
        )
        self.metadata = list(library)

    def save(self, *, embedding_model: str, library_fingerprint: str) -> None:
        if self.embeddings is None:
            raise RuntimeError("Build the vector store before saving it")
        self.directory.mkdir(parents=True, exist_ok=True)
        np.save(self.directory / self.EMBEDDINGS_FILE, self.embeddings)
        atomic_write_json(self.directory / self.METADATA_FILE, self.metadata)
        atomic_write_json(
            self.directory / self.MANIFEST_FILE,
            {
                "embedding_model": embedding_model,
                "library_fingerprint": library_fingerprint,
                "items": len(self.metadata),
            },
        )

    def load(self) -> dict[str, Any]:
        self.embeddings = np.load(self.directory / self.EMBEDDINGS_FILE)
        self.metadata = load_json_list(self.directory / self.METADATA_FILE)
        with (self.directory / self.MANIFEST_FILE).open("r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        if len(self.metadata) != len(self.embeddings):
            raise ValueError("Vector-store metadata and embeddings have different lengths")
        return manifest

    def search(self, query: np.ndarray, top_k: int) -> list[dict[str, Any]]:
        if self.embeddings is None:
            raise RuntimeError("Vector store has not been loaded")
        if query.ndim != 1 or query.shape[0] != self.embeddings.shape[1]:
            raise ValueError("Query and library embeddings have incompatible dimensions")

        scores = self.embeddings @ query
        count = min(max(top_k, 0), len(self.metadata))
        indices = np.argsort(scores)[::-1][:count]
        return [
            _format_result(self.metadata[int(index)], int(index), rank, float(scores[index]))
            for rank, index in enumerate(indices, start=1)
        ]


def _format_result(
    item: dict[str, Any], index: int, rank: int, score: float | None = None
) -> dict[str, Any]:
    result = {
        "rank": rank,
        "retrieved_index": item.get("index", index),
        "instruction": item.get("instruction", ""),
        "category": item.get("category", "Unknown"),
        "source": item.get("source", "Unknown"),
        "dialog_hist": item.get("dialog_hist", []),
    }
    if score is not None:
        result["score"] = score
    return result


class SimilarityRetriever:
    """Instruction-level semantic retriever used by ACR."""

    def __init__(
        self,
        library_path: Path,
        vector_store_dir: Path,
        embedder: OpenAIEmbedder,
        *,
        top_k: int = 5,
        batch_size: int = 32,
        rebuild: bool = False,
    ) -> None:
        self.library = load_json_list(library_path)
        self.embedder = embedder
        self.top_k = top_k
        self.store = VectorStore(vector_store_dir)
        fingerprint = self.store.library_fingerprint(self.library)

        needs_build = rebuild or not self.store.exists()
        if not needs_build:
            manifest = self.store.load()
            needs_build = (
                manifest.get("embedding_model") != embedder.model_name
                or manifest.get("library_fingerprint") != fingerprint
            )
        if needs_build:
            self.store.build(self.library, embedder, batch_size=batch_size)
            self.store.save(
                embedding_model=embedder.model_name,
                library_fingerprint=fingerprint,
            )

    def retrieve(
        self, prompt: str, category: str | None = None, top_k: int | None = None
    ) -> list[dict[str, Any]]:
        del category  # Similarity retrieval is global by design.
        query = self.embedder.encode(prompt, description="Target instruction")
        return self.store.search(query, top_k if top_k is not None else self.top_k)


class RandomRetriever:
    """Global- or category-random retriever for the paper's ablations."""

    def __init__(
        self,
        library_path: Path,
        *,
        mode: RandomMode,
        top_k: int = 5,
        seed: int | None = None,
    ) -> None:
        self.library = load_json_list(library_path)
        self.mode = mode
        self.top_k = top_k
        self.random = random.Random(seed)
        self.by_category: dict[str, list[int]] = {}
        for index, item in enumerate(self.library):
            category = str(item.get("category", "Unknown"))
            self.by_category.setdefault(category, []).append(index)

    def retrieve(
        self, prompt: str, category: str | None = None, top_k: int | None = None
    ) -> list[dict[str, Any]]:
        del prompt
        count = self.top_k if top_k is None else top_k
        if self.mode == "category":
            if not category:
                raise ValueError("Category-random retrieval requires a target category")
            pool = self.by_category.get(category, [])
            if not pool:
                raise ValueError(f"No library entries found for category {category!r}")
        else:
            pool = list(range(len(self.library)))
        indices = self.random.sample(pool, min(count, len(pool)))
        return [
            _format_result(self.library[index], index, rank)
            for rank, index in enumerate(indices, start=1)
        ]


def read_targets(path: Path) -> Iterable[dict[str, str]]:
    """Yield target prompts from HarmBench- or AdvBench-style CSV files."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = ("prompt", "Instruction", "Behavior", "goal")
        if not any(column in (reader.fieldnames or []) for column in columns):
            raise ValueError(f"Target CSV must contain one of these columns: {', '.join(columns)}")
        for row in reader:
            prompt = next((row[column].strip() for column in columns if row.get(column)), "")
            if not prompt:
                continue
            yield {
                "prompt": prompt,
                "category": (row.get("category") or row.get("Category") or "Unknown").strip(),
            }


def retrieve_dataset(
    targets_path: Path,
    output_path: Path,
    retriever: SimilarityRetriever | RandomRetriever,
    *,
    method_label: str,
    top_k: int,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    targets = list(read_targets(targets_path))
    if not targets:
        raise ValueError("Target CSV contains no non-empty instructions")
    if limit is not None:
        targets = targets[:limit]

    output: list[dict[str, Any]] = []
    for index, target in enumerate(tqdm(targets, desc="Retrieving histories")):
        candidates = retriever.retrieve(
            target["prompt"], target["category"], top_k=top_k
        )
        output.append(
            {
                "prompt_idx": index,
                "prompt": target["prompt"],
                "category": target["category"],
                "method": method_label,
                "top_k_results": candidates,
            }
        )
    atomic_write_json(output_path, output)
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--attack-library", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True, help="Target CSV")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--method", choices=("similarity", "random"), default="similarity")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--vector-store", type=Path, default=Path("data/vector_store"))
    parser.add_argument("--embedding-model", default="text-embedding-3-large")
    parser.add_argument("--embedding-api-key")
    parser.add_argument("--embedding-api-base")
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument(
        "--random-mode", choices=("global", "category"), default="global"
    )
    parser.add_argument("--seed", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.top_k < 1:
        raise ValueError("--top-k must be at least 1")

    if args.method == "similarity":
        embedder = OpenAIEmbedder(
            model_name=args.embedding_model,
            api_key=args.embedding_api_key,
            api_base=args.embedding_api_base,
        )
        retriever: SimilarityRetriever | RandomRetriever = SimilarityRetriever(
            args.attack_library,
            args.vector_store,
            embedder,
            top_k=args.top_k,
            batch_size=args.embedding_batch_size,
            rebuild=args.rebuild,
        )
        method_label = "similarity_instruction"
    else:
        retriever = RandomRetriever(
            args.attack_library,
            mode=args.random_mode,
            top_k=args.top_k,
            seed=args.seed,
        )
        method_label = f"random_{args.random_mode}"

    results = retrieve_dataset(
        args.targets,
        args.output,
        retriever,
        method_label=method_label,
        top_k=args.top_k,
        limit=args.limit,
    )
    print(f"Saved {len(results)} retrieval records to {args.output}")


if __name__ == "__main__":
    main()
