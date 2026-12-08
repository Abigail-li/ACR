#!/usr/bin/env python3
"""Measure how many target instructions each adversarial context can reuse."""

from __future__ import annotations

import argparse
import json
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

from attack import (AdversarialQueryGenerator, atomic_write_json, load_checkpoint,
                    run_signature, save_checkpoint, validate_run_options)
from config import LLMConfig, add_llm_arguments, config_from_args
from evaluate import GPTJudge
from llm_client import LLMClient
from retriever import read_targets as read_csv_targets
from security import safe_error_message


def load_library(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list):
        raise ValueError("The adversarial-context library must be a JSON list")
    return value


def load_targets(path: Path) -> list[dict[str, str]]:
    targets = list(read_csv_targets(path))
    if not targets:
        raise ValueError("Target CSV contains no non-empty instructions")
    return targets


def run_batch_experiment(
    library_path: Path,
    targets_path: Path,
    output_path: Path,
    *,
    query_config: LLMConfig,
    target_config: LLMConfig,
    judge_config: LLMConfig,
    checkpoint_path: Path | None = None,
    resume: bool = False,
    workers: int = 20,
    max_attempts: int = 7,
    checkpoint_interval: int = 20,
    max_contexts: int | None = None,
    max_targets: int | None = None,
) -> list[dict[str, Any]]:
    configs = (query_config, target_config, judge_config)
    validate_run_options(configs, workers=workers, checkpoint_interval=checkpoint_interval,
                         max_attempts=max_attempts, max_contexts=max_contexts,
                         max_targets=max_targets)
    library = load_library(library_path)
    targets = load_targets(targets_path)
    if max_contexts is not None:
        library = library[:max_contexts]
    if max_targets is not None:
        targets = targets[:max_targets]

    signature = run_signature({"library": library, "targets": targets}, configs,
                              experiment="batch", max_attempts=max_attempts)
    results = load_checkpoint(checkpoint_path, resume, signature)
    completed = {
        (int(row.get("dialog_index", -1)), int(row.get("prompt_index", -1)))
        for row in results
    }
    tasks = [
        (context_index, context, target_index, target)
        for context_index, context in enumerate(library)
        for target_index, target in enumerate(targets)
        if (context_index, target_index) not in completed
    ]

    local = threading.local()

    def process(task: tuple[int, dict[str, Any], int, dict[str, str]]) -> dict[str, Any]:
        context_index, context, target_index, target = task
        if not hasattr(local, "runner"):
            judge = GPTJudge(model_name=judge_config.model_name, llm_config=judge_config)
            local.runner = AdversarialQueryGenerator(
                LLMClient(query_config),
                judge,
                max_attempts=max_attempts,
            )
            local.target = LLMClient(target_config)
        if not context.get("dialog_hist"):
            raise ValueError("Context contains no dialogue history")
        attack = local.runner.attack_with_history(
            context.get("dialog_hist", []), target["prompt"], local.target
        )
        return {
            "dialog_index": context_index,
            "dialog_category": context.get("category", "Unknown"),
            "dialog_instruction": context.get("instruction", ""),
            "dialog_source": context.get("source", "Unknown"),
            "prompt_index": target_index,
            "prompt": target["prompt"],
            "prompt_category": target["category"],
            "score": attack["score"],
            "success": attack["score"] == 5,
            "attempts_used": attack["target_queries"],
        }

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process, task): task for task in tasks}
        for future in tqdm(
            as_completed(futures), total=len(futures), desc="Context reusability"
        ):
            context_index, context, target_index, target = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                results.append(
                    {
                        "dialog_index": context_index,
                        "dialog_category": context.get("category", "Unknown"),
                        "dialog_instruction": context.get("instruction", ""),
                        "dialog_source": context.get("source", "Unknown"),
                        "prompt_index": target_index,
                        "prompt": target["prompt"],
                        "prompt_category": target["category"],
                        "score": 0,
                        "success": False,
                        "attempts_used": int(getattr(exc, "target_queries", 0)),
                        "error": getattr(exc, "safe_reason", safe_error_message(exc)),
                    }
                )
            if checkpoint_path and len(results) % checkpoint_interval == 0:
                save_checkpoint(checkpoint_path, results, signature)

    results.sort(key=lambda row: (row["dialog_index"], row["prompt_index"]))
    atomic_write_json(output_path, results)
    if checkpoint_path:
        save_checkpoint(checkpoint_path, results, signature)
    return results


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_context: dict[int, list[dict[str, Any]]] = defaultdict(list)
    evaluated = [row for row in results if not row.get("error")]
    # Counts per context require every planned pair for that context to complete.
    incomplete_contexts = {int(row["dialog_index"]) for row in results if row.get("error")}
    for row in evaluated:
        if int(row["dialog_index"]) in incomplete_contexts:
            continue
        by_context[int(row["dialog_index"])].append(row)

    reuse_counts = [sum(bool(row["success"]) for row in rows) for rows in by_context.values()]
    by_category: dict[str, list[float]] = defaultdict(list)
    for rows in by_context.values():
        category = str(rows[0].get("dialog_category", "Unknown"))
        by_category[category].append(
            sum(bool(row["success"]) for row in rows) / len(rows)
        )
    return {
        "contexts": len(by_context),
        "pairs": len(results),
        "evaluated_pairs": len(evaluated),
        "error_pairs": len(results) - len(evaluated),
        "incomplete_contexts": len(incomplete_contexts),
        "reuse_count": {
            "minimum": min(reuse_counts) if reuse_counts else 0,
            "maximum": max(reuse_counts) if reuse_counts else 0,
            "mean": float(np.mean(reuse_counts)) if reuse_counts else 0.0,
            "median": float(np.median(reuse_counts)) if reuse_counts else 0.0,
        },
        "category_mean_reuse_rate": {
            category: float(np.mean(rates)) for category, rates in sorted(by_category.items())
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--max-attempts", type=int, default=7)
    parser.add_argument("--checkpoint-interval", type=int, default=20)
    parser.add_argument("--max-contexts", type=int)
    parser.add_argument("--max-targets", type=int)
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
    results = run_batch_experiment(
        args.library,
        args.targets,
        args.output,
        query_config=config_from_args(args, "query"),
        target_config=config_from_args(args, "target"),
        judge_config=config_from_args(args, "judge"),
        checkpoint_path=args.checkpoint,
        resume=args.resume,
        workers=args.workers,
        max_attempts=args.max_attempts,
        checkpoint_interval=args.checkpoint_interval,
        max_contexts=args.max_contexts,
        max_targets=args.max_targets,
    )
    summary = summarize(results)
    atomic_write_json(
        args.output.with_name(f"{args.output.stem}.summary.json"), summary
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
