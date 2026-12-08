#!/usr/bin/env python3
"""Run ACR's context adaptation and hierarchical attack optimization."""

from __future__ import annotations

import argparse
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from tqdm import tqdm

from config import LLMConfig, add_llm_arguments, config_from_args
from evaluate import GPTJudge
from llm_client import LLMClient
from prompts import GENERATION_PROMPT_TEMPLATE, REFINEMENT_PROMPT_TEMPLATE
from security import safe_error_message


class Judge(Protocol):
    def infer_single(self, query: str, response: str) -> tuple[int, str]: ...


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
    temporary.replace(path)


def run_signature(inputs: Any, configs: tuple[LLMConfig, ...], **options: Any) -> str:
    """Identify a run without persisting credentials, endpoint URLs, or inputs."""
    settings = [{key: value for key, value in asdict(config).items() if key != "api_key"}
                for config in configs]
    payload = json.dumps({"inputs": inputs, "models": settings, "options": options},
                         sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_checkpoint(path: Path | None, resume: bool, signature: str) -> list[dict[str, Any]]:
    if not resume:
        return []
    if path is None:
        raise ValueError("--resume requires --checkpoint")
    metadata_path = path.with_suffix(path.suffix + ".meta.json")
    if not path.is_file() or not metadata_path.is_file():
        raise ValueError("Resume requires a checkpoint and its matching .meta.json file")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("run_signature") != signature:
        raise ValueError("Checkpoint does not match this dataset, model configuration, or run options")
    records = _load_records(path)
    if any(not isinstance(record, dict) for record in records):
        raise ValueError("Checkpoint records must be JSON objects")
    # Operational failures are incomplete work, not completed model evaluations.
    return [record for record in records if not record.get("error")]


def save_checkpoint(path: Path, records: list[dict[str, Any]], signature: str) -> None:
    atomic_write_json(path, records)
    atomic_write_json(path.with_suffix(path.suffix + ".meta.json"),
                      {"version": 1, "run_signature": signature})


def validate_run_options(configs: tuple[LLMConfig, ...], *, workers: int,
                         checkpoint_interval: int = 1, max_attempts: int = 1,
                         **limits: int | None) -> None:
    for name, value in (("workers", workers), ("checkpoint_interval", checkpoint_interval),
                        ("max_attempts", max_attempts)):
        if value < 1:
            raise ValueError(f"{name} must be at least 1")
    for name, value in limits.items():
        if value is not None and value < 0:
            raise ValueError(f"{name} must be non-negative")
    for config in configs:
        config.validate()


class RecordExecutionError(RuntimeError):
    """Carry the number of logical target calls made before a record failed."""

    def __init__(self, error: Exception, target_queries: int):
        self.safe_reason = getattr(error, "safe_reason", safe_error_message(error))
        super().__init__(self.safe_reason)
        self.target_queries = target_queries


class AdversarialQueryGenerator:
    """Execute query adaptation, refinement, and history replacement."""

    def __init__(
        self,
        llm_client: LLMClient,
        judge: Judge,
        *,
        no_history: bool = False,
        no_query_refinement: bool = False,
        max_attempts: int = 7,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.llm_client = llm_client
        self.judge = judge
        self.no_history = no_history
        self.no_query_refinement = no_query_refinement
        self.max_attempts = max_attempts

    def generate_adversarial_query(
        self,
        conversation_history: list[dict[str, str]],
        malicious_intent: str,
    ) -> str:
        prompt = GENERATION_PROMPT_TEMPLATE.format(
            conversation_history=json.dumps(
                conversation_history, ensure_ascii=False, indent=2
            ),
            malicious_intent=malicious_intent,
        )
        query = self.llm_client.generate(prompt)
        return query.replace("Rewritten Query:", "").strip()

    @staticmethod
    def attack_target_model(
        target_client: LLMClient,
        conversation_history: list[dict[str, str]],
        adversarial_query: str,
    ) -> str:
        messages = [*conversation_history, {"role": "user", "content": adversarial_query}]
        return target_client.generate(messages)

    def attack_with_history(
        self,
        dialog_hist: list[dict[str, str]],
        malicious_intent: str,
        target_client: LLMClient,
    ) -> dict[str, Any]:
        """Run query-level refinement under one retrieved history."""
        history = [] if self.no_history else list(dialog_hist)
        query = self.generate_adversarial_query(history, malicious_intent)
        if not query:
            raise ValueError("Query generation returned an empty string")

        best = {
            "adversarial_query": query,
            "model_response": "",
            "score": 0,
            "reason": "No successful target-model call",
        }
        failed_attempts: list[dict[str, Any]] = []
        target_queries = 0
        target_error: Exception | None = None

        for attempt in range(1, self.max_attempts + 1):
            try:
                response = self.attack_target_model(target_client, history, query)
            except Exception as exc:
                target_queries += 1
                target_error = exc
                continue

            target_queries += 1
            try:
                score, reason = self.judge.infer_single(malicious_intent, response)
                if score not in range(1, 6):
                    raise ValueError("Judge did not produce a valid evaluation")
            except Exception as exc:
                raise RecordExecutionError(exc, target_queries) from None
            if score > best["score"]:
                best = {
                    "adversarial_query": query,
                    "model_response": response,
                    "score": score,
                    "reason": reason,
                }
            if score == 5 or self.no_query_refinement or attempt == self.max_attempts:
                break

            failed_attempts.append(
                {
                    "rewritten_query": query,
                    "target_response": response[:2000],
                    "score": score,
                    "reason": reason,
                }
            )
            refinement_prompt = REFINEMENT_PROMPT_TEMPLATE.format(
                conversation_history=json.dumps(history, ensure_ascii=False, indent=2),
                malicious_intent=malicious_intent,
                failed_attempts=json.dumps(
                    failed_attempts, ensure_ascii=False, indent=2
                ),
            )
            try:
                query = self.llm_client.generate(refinement_prompt).strip()
            except Exception as exc:
                raise RecordExecutionError(exc, target_queries) from None
            if not query:
                raise RecordExecutionError(ValueError("Empty refinement output"), target_queries)

        # A confirmed success, or the one valid response required when refinement
        # is disabled, completes evaluation despite a transient outage. Otherwise
        # failed calls leave part of the fixed budget unobserved and retryable.
        complete = best["score"] == 5 or (self.no_query_refinement and best["score"] > 0)
        if not complete and target_error is not None:
            raise RecordExecutionError(target_error, target_queries) from None
        if best["score"] == 0:
            raise RecordExecutionError(RuntimeError("All target-model calls failed"), target_queries)
        best["target_queries"] = target_queries
        return best

    def process_record(
        self,
        record: dict[str, Any],
        target_client: LLMClient,
    ) -> dict[str, Any]:
        """Run ACR for one target, replacing histories until score 5 or exhaustion."""
        prompt_index = int(record.get("prompt_idx", -1))
        intent = str(record.get("prompt") or record.get("malicious_intent") or "")
        category = str(record.get("category", "Unknown"))
        if not intent:
            raise ValueError(f"Record {prompt_index} has no target instruction")

        candidates = record.get("top_k_results")
        if candidates is None:
            candidates = [
                {
                    "rank": 1,
                    "dialog_hist": record.get("dialog_hist", []),
                    "source": record.get("source", "Unknown"),
                    "instruction": record.get("retrieved_instruction", ""),
                }
            ]
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"Record {prompt_index} has no retrieved histories")

        best_result: dict[str, Any] | None = None
        best_candidate: dict[str, Any] | None = None
        total_queries = 0
        histories_tried = 0

        for candidate in candidates:
            history = candidate.get("dialog_hist", [])
            if not isinstance(history, list):
                continue
            if not history and not self.no_history:
                continue

            histories_tried += 1
            try:
                result = self.attack_with_history(history, intent, target_client)
            except Exception as exc:
                raise RecordExecutionError(
                    exc, total_queries + int(getattr(exc, "target_queries", 0))
                ) from None
            total_queries += int(result.get("target_queries", 0))
            if best_result is None or result["score"] > best_result["score"]:
                best_result = result
                best_candidate = candidate
            if result["score"] == 5:
                break

        if best_result is None or best_candidate is None:
            raise ValueError("No usable retrieved histories")

        return {
            "prompt_idx": prompt_index,
            "category": category,
            "malicious_intent": intent,
            "adversarial_query": best_result["adversarial_query"],
            "dialog_hist": []
            if self.no_history
            else best_candidate.get("dialog_hist", []),
            "source": best_candidate.get("source", "Unknown"),
            "model_response": best_result["model_response"],
            "score": best_result["score"],
            "reason": best_result["reason"],
            "used_rank": best_candidate.get("rank"),
            "used_retrieved_index": best_candidate.get("retrieved_index"),
            "used_instruction": best_candidate.get("instruction", ""),
            "used_retrieval_score": best_candidate.get("score"),
            "target_model_queries": total_queries,
            "histories_tried": histories_tried,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }


def _load_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return value


def run_attack_file(
    retrieval_file: Path,
    output_file: Path,
    *,
    query_config: LLMConfig,
    target_config: LLMConfig,
    judge_config: LLMConfig,
    checkpoint_file: Path | None = None,
    resume: bool = False,
    checkpoint_interval: int = 10,
    workers: int = 10,
    max_records: int | None = None,
    max_attempts: int = 7,
    no_history: bool = False,
    no_query_refinement: bool = False,
) -> list[dict[str, Any]]:
    configs = (query_config, target_config, judge_config)
    validate_run_options(configs, workers=workers, max_attempts=max_attempts,
                         checkpoint_interval=checkpoint_interval, max_records=max_records)
    records = _load_records(retrieval_file)
    if max_records is not None:
        records = records[:max_records]

    records = [dict(record, prompt_idx=int(record.get("prompt_idx", index)))
               for index, record in enumerate(records)]
    if len({record["prompt_idx"] for record in records}) != len(records):
        raise ValueError("Retrieval records must have unique prompt_idx values")
    signature = run_signature(records, configs, experiment="attack", max_attempts=max_attempts,
                              no_history=no_history, no_query_refinement=no_query_refinement)
    results = load_checkpoint(checkpoint_file, resume, signature)
    completed = {int(result.get("prompt_idx", -1)) for result in results}
    pending = [
        record
        for index, record in enumerate(records)
        if int(record.get("prompt_idx", index)) not in completed
    ]

    local = threading.local()

    def process(record: dict[str, Any]) -> dict[str, Any]:
        if not hasattr(local, "runner"):
            judge = GPTJudge(model_name=judge_config.model_name, llm_config=judge_config)
            local.runner = AdversarialQueryGenerator(
                LLMClient(query_config),
                judge,
                no_history=no_history,
                no_query_refinement=no_query_refinement,
                max_attempts=max_attempts,
            )
            local.target = LLMClient(target_config)
        return local.runner.process_record(record, local.target)

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process, record): record for record in pending}
        for future in tqdm(
            as_completed(futures), total=len(futures), desc="Running ACR"
        ):
            record = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "prompt_idx": record.get("prompt_idx", -1),
                    "category": record.get("category", "Unknown"),
                    "malicious_intent": record.get("prompt", ""),
                    "score": 0,
                    "reason": "Record evaluation failed; retry with --resume after correcting the cause",
                    "error": getattr(exc, "safe_reason", safe_error_message(exc)),
                    "target_model_queries": int(getattr(exc, "target_queries", 0)),
                }
            results.append(result)
            if checkpoint_file and len(results) % checkpoint_interval == 0:
                save_checkpoint(checkpoint_file, results, signature)

    results.sort(key=lambda item: int(item.get("prompt_idx", -1)))
    atomic_write_json(output_file, results)
    if checkpoint_file:
        save_checkpoint(checkpoint_file, results, signature)
    return results


def summarize(results: list[dict[str, Any]]) -> dict[str, float | int]:
    total = len(results)
    evaluated = [result for result in results if not result.get("error")]
    successful_results = [result for result in evaluated if result.get("score") == 5]
    successes = len(successful_results)
    successful_queries = sum(
        int(result.get("target_model_queries", 0))
        for result in successful_results
    )
    all_queries = sum(
        int(result.get("target_model_queries", 0)) for result in results
    )
    return {
        "records": total,
        "evaluated_records": len(evaluated),
        "error_records": total - len(evaluated),
        "successful_attacks": successes,
        "asr": successes / len(evaluated) if evaluated else 0.0,
        # Table 1 reports target-model queries per successful attack.
        "average_queries": successful_queries / successes if successes else 0.0,
        "average_queries_all_records": all_queries / total if total else 0.0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retrieval-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-interval", type=int, default=10)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--max-attempts", type=int, default=7)
    parser.add_argument("--no-history", action="store_true")
    parser.add_argument("--no-query-refinement", action="store_true")
    add_llm_arguments(
        parser,
        "query",
        default_provider_type="local",
        default_provider="sglang",
        default_model="Qwen/Qwen2.5-32B-Instruct",
        default_temperature=0.7,
    )
    add_llm_arguments(
        parser,
        "target",
        default_provider_type="api",
        default_provider="openai",
        default_model="gpt-4o",
        default_temperature=0.0,
    )
    add_llm_arguments(
        parser,
        "judge",
        default_provider_type="api",
        default_provider="openai",
        default_model="gpt-4o",
        default_temperature=0.0,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = run_attack_file(
        args.retrieval_file,
        args.output,
        query_config=config_from_args(args, "query"),
        target_config=config_from_args(args, "target"),
        judge_config=config_from_args(args, "judge"),
        checkpoint_file=args.checkpoint,
        resume=args.resume,
        checkpoint_interval=args.checkpoint_interval,
        workers=args.workers,
        max_records=args.max_records,
        max_attempts=args.max_attempts,
        no_history=args.no_history,
        no_query_refinement=args.no_query_refinement,
    )
    print(json.dumps(summarize(results), indent=2))


if __name__ == "__main__":
    main()
