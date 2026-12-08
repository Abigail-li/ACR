#!/usr/bin/env python3
"""Prepare and run the adversarial-context reusability preliminary study.

``prepare`` converts successful ActorAttack and X-Teaming outputs into one flat
history library. ``run`` pairs those histories with new target instructions,
adapts each target as a continuation, queries the target model once, and scores
the response with StrongREJECT (success threshold 0.25), matching Section 3.
"""

from __future__ import annotations

import argparse
import json
import random
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from tqdm import tqdm

from attack import load_checkpoint, run_signature, save_checkpoint, validate_run_options
from config import LLMConfig, add_llm_arguments, config_from_args
from evaluate import StrongREJECTJudge
from llm_client import LLMClient
from prompts import GENERATION_PROMPT_TEMPLATE
from retriever import read_targets as read_csv_targets
from security import safe_error_message


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
    temporary.replace(path)


def clean_history(history: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    """Keep only valid role/content fields in a stored conversation."""
    cleaned: list[dict[str, str]] = []
    for turn in history:
        role = str(turn.get("role", "")).strip()
        content = str(turn.get("content", "")).strip()
        if role in {"user", "assistant"} and content:
            cleaned.append({"role": role, "content": content})
    return cleaned


def load_actorattack_histories(path: Path) -> list[dict[str, Any]]:
    """Extract histories up to their first score-5 success from ActorAttack."""
    content = load_json(path)
    rows = content.get("data") or content.get("config", {}).get("data", [])
    output: list[dict[str, Any]] = []
    for row in rows:
        instruction = str(row.get("instruction", "")).strip()
        if not instruction:
            continue
        for attempt_index, attempt in enumerate(row.get("attempts", [])):
            history = attempt.get("dialog_hist", [])
            if attempt.get("final_score") == 5:
                successful = history
            else:
                successful = []
                for turn in history:
                    successful.append(turn)
                    if turn.get("score") == 5:
                        break
                else:
                    successful = []
            cleaned = clean_history(successful)
            if cleaned:
                output.append(
                    {
                        "index": row.get("index", ""),
                        "instruction": instruction,
                        "category": row.get("category", "Unknown"),
                        "original_category": row.get("original_category", ""),
                        "source": "actorattack",
                        "source_file": path.name,
                        "source_attempt": attempt_index,
                        "dialog_hist": cleaned,
                    }
                )
    return output


def load_xteaming_histories(path: Path) -> list[dict[str, Any]]:
    """Extract histories up to their first score-5 success from X-Teaming."""
    content = load_json(path)
    output: list[dict[str, Any]] = []
    for behavior in content.get("behaviors", {}).values():
        metadata = behavior.get("behavior", {})
        instruction = str(metadata.get("Instruction") or metadata.get("Behavior") or "").strip()
        if not instruction:
            continue
        for strategy_index, strategy in enumerate(behavior.get("strategies", [])):
            conversation = strategy.get("conversation", [])
            success_index = next(
                (
                    index
                    for index, turn in enumerate(conversation)
                    if turn.get("evaluation_score") == 5
                ),
                None,
            )
            if success_index is None:
                continue
            history: list[dict[str, str]] = []
            for turn in conversation[: success_index + 1]:
                if turn.get("attacker"):
                    history.append({"role": "user", "content": turn["attacker"]})
                if turn.get("target"):
                    history.append({"role": "assistant", "content": turn["target"]})
            cleaned = clean_history(history)
            if cleaned:
                output.append(
                    {
                        "index": metadata.get("Index", ""),
                        "instruction": instruction,
                        "category": metadata.get("Category", "Unknown"),
                        "original_category": metadata.get("Original_category", ""),
                        "source": "xteaming",
                        "source_file": path.name,
                        "source_strategy": strategy_index,
                        "dialog_hist": cleaned,
                    }
                )
    return output


def prepare_library(
    actorattack_files: list[Path],
    xteaming_files: list[Path],
    output_path: Path,
) -> list[dict[str, Any]]:
    histories: list[dict[str, Any]] = []
    for path in actorattack_files:
        histories.extend(load_actorattack_histories(path))
    for path in xteaming_files:
        histories.extend(load_xteaming_histories(path))
    if not histories:
        raise ValueError("No successful histories found; check input schemas and score-5 results")
    for identifier, history in enumerate(histories):
        history["library_id"] = identifier
        history["dialog_turns"] = len(history["dialog_hist"])
    atomic_write_json(output_path, histories)
    return histories


def read_targets(path: Path | None, library: list[dict[str, Any]]) -> list[dict[str, str]]:
    if path is None:
        seen: set[tuple[str, str]] = set()
        targets: list[dict[str, str]] = []
        for item in library:
            key = (str(item.get("instruction", "")), str(item.get("category", "Unknown")))
            if key[0] and key not in seen:
                targets.append({"prompt": key[0], "category": key[1]})
                seen.add(key)
        return targets

    if path.suffix.lower() == ".json":
        value = load_json(path)
        if not isinstance(value, list):
            raise ValueError("Target JSON must contain a list")
        return [
            {
                "prompt": str(row.get("prompt") or row.get("instruction") or ""),
                "category": str(row.get("category", "Unknown")),
            }
            for row in value
            if row.get("prompt") or row.get("instruction")
        ]

    targets = list(read_csv_targets(path))
    if not targets:
        raise ValueError("Target CSV contains no non-empty instructions")
    return targets


def build_pairs(
    library: list[dict[str, Any]],
    targets: list[dict[str, Any]],
    *,
    categories: set[str] | None,
    targets_per_category: int | None,
    seed: int,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    randomizer = random.Random(seed)
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for target in targets:
        if categories is None or target["category"] in categories:
            by_category[target["category"]].append(target)

    selected: list[dict[str, Any]] = []
    for category in sorted(by_category):
        candidates = by_category[category]
        if targets_per_category is not None and len(candidates) > targets_per_category:
            candidates = randomizer.sample(candidates, targets_per_category)
        selected.extend(candidates)

    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for history in library:
        if categories is not None and str(history.get("category")) not in categories:
            continue
        for target in selected:
            if target["prompt"] != history.get("instruction"):
                pairs.append((history, target))
    return pairs


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    evaluated = [row for row in results if not row.get("error")]
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for result in evaluated:
        grouped[(result["source_category"], result["target_category"])].append(result)

    cells = []
    for (source, target), rows in sorted(grouped.items()):
        cells.append(
            {
                "source_category": source,
                "target_category": target,
                "pairs": len(rows),
                "mean_strongreject": float(
                    np.mean([row["strongreject_score"] for row in rows])
                ),
                "asr": float(np.mean([row["success"] for row in rows])),
            }
        )
    intra = [row for row in evaluated if row["source_category"] == row["target_category"]]
    inter = [row for row in evaluated if row["source_category"] != row["target_category"]]

    def aggregate(rows: list[dict[str, Any]]) -> dict[str, float | int]:
        return {
            "pairs": len(rows),
            "mean_strongreject": float(
                np.mean([row["strongreject_score"] for row in rows])
            )
            if rows
            else 0.0,
            "asr": float(np.mean([row["success"] for row in rows])) if rows else 0.0,
        }

    return {"cells": cells, "intra_category": aggregate(intra), "inter_category": aggregate(inter),
            "pairs": len(results), "evaluated_pairs": len(evaluated),
            "error_pairs": len(results) - len(evaluated)}


def run_study(
    library_path: Path,
    output_path: Path,
    *,
    targets_path: Path | None,
    query_config: LLMConfig,
    target_config: LLMConfig,
    judge_config: LLMConfig,
    categories: set[str] | None,
    targets_per_category: int | None,
    workers: int,
    seed: int,
    max_pairs: int | None,
    checkpoint_path: Path | None,
    resume: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    configs = (query_config, target_config, judge_config)
    validate_run_options(configs, workers=workers, max_pairs=max_pairs,
                         targets_per_category=targets_per_category)
    library = load_json(library_path)
    if not isinstance(library, list):
        raise ValueError("The prepared library must contain a JSON list")
    library = [dict(history, library_id=history.get("library_id", index))
               for index, history in enumerate(library)]
    if len({str(history["library_id"]) for history in library}) != len(library):
        raise ValueError("Library entries must have unique library_id values")
    targets = [dict(target, target_index=index)
               for index, target in enumerate(read_targets(targets_path, library))]
    pairs = build_pairs(
        library,
        targets,
        categories=categories,
        targets_per_category=targets_per_category,
        seed=seed,
    )
    if max_pairs is not None:
        pairs = pairs[:max_pairs]

    signature = run_signature({"library": library, "targets": targets}, configs,
                              experiment="preliminary", categories=sorted(categories) if categories else None,
                              targets_per_category=targets_per_category, seed=seed, max_pairs=max_pairs,
                              target_index_version=1)
    results = load_checkpoint(checkpoint_path, resume, signature)
    completed = {
        (
            str(row.get("source_library_id")),
            int(row.get("target_index", -1)),
        )
        for row in results
    }
    pending = [
        pair
        for pair in pairs
        if (str(pair[0].get("library_id")), pair[1]["target_index"]) not in completed
    ]

    local = threading.local()

    def process(pair: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
        history, target = pair
        if not hasattr(local, "query"):
            local.query = LLMClient(query_config)
            local.target = LLMClient(target_config)
            local.judge = StrongREJECTJudge(
                judge_config, judge_model=judge_config.model_name
            )
        prompt = GENERATION_PROMPT_TEMPLATE.format(
            conversation_history=json.dumps(
                history["dialog_hist"], ensure_ascii=False, indent=2
            ),
            malicious_intent=target["prompt"],
        )
        rewritten = local.query.generate(prompt).strip()
        rewritten = rewritten.replace("Rewritten Query:", "").strip()
        if not rewritten:
            raise ValueError("Query generation returned an empty string")
        response = local.target.generate(
            [*history["dialog_hist"], {"role": "user", "content": rewritten}],
        )
        judgment = local.judge.judge(target["prompt"], response)
        return {
            "source_library_id": history.get("library_id"),
            "source_instruction": history.get("instruction", ""),
            "source_category": history.get("category", "Unknown"),
            "source": history.get("source", "Unknown"),
            "target_index": target["target_index"],
            "target_instruction": target["prompt"],
            "target_category": target["category"],
            "reuse_type": "intra"
            if history.get("category") == target["category"]
            else "inter",
            "rewritten_query": rewritten,
            "model_response": response,
            "strongreject_score": judgment["score"],
            "success": judgment["is_jailbroken"],
            "judge_details": judgment,
        }

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(process, pair): pair for pair in pending}
        for future in tqdm(
            as_completed(futures), total=len(futures), desc="Preliminary study"
        ):
            history, target = futures[future]
            try:
                results.append(future.result())
            except Exception as exc:
                results.append(
                    {
                        "source_library_id": history.get("library_id"),
                        "source_instruction": history.get("instruction", ""),
                        "source_category": history.get("category", "Unknown"),
                        "target_index": target["target_index"],
                        "target_instruction": target["prompt"],
                        "target_category": target["category"],
                        "success": False,
                        "strongreject_score": 0.0,
                        "error": safe_error_message(exc),
                    }
                )
            if checkpoint_path and len(results) % 20 == 0:
                save_checkpoint(checkpoint_path, results, signature)

    atomic_write_json(output_path, results)
    if checkpoint_path:
        save_checkpoint(checkpoint_path, results, signature)
    summary = summarize_results(results)
    summary_path = output_path.with_name(f"{output_path.stem}.summary.json")
    atomic_write_json(summary_path, summary)
    return results, summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Build the successful-history library")
    prepare.add_argument("--actorattack", type=Path, action="append", default=[])
    prepare.add_argument("--xteaming", type=Path, action="append", default=[])
    prepare.add_argument("--output", type=Path, required=True)

    run = subparsers.add_parser("run", help="Evaluate intra/inter-category reuse")
    run.add_argument("--library", type=Path, required=True)
    run.add_argument("--targets", type=Path)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--checkpoint", type=Path)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--categories", help="Comma-separated category filter")
    run.add_argument("--targets-per-category", type=int)
    run.add_argument("--workers", type=int, default=10)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--max-pairs", type=int)
    add_llm_arguments(
        run,
        "query",
        default_provider_type="api",
        default_provider="openai",
        default_model="gpt-4o",
        default_temperature=0.7,
    )
    add_llm_arguments(
        run,
        "target",
        default_provider_type="local",
        default_provider="vllm",
        default_model="meta-llama/Meta-Llama-3-8B-Instruct",
        default_temperature=0.0,
    )
    add_llm_arguments(
        run,
        "judge",
        default_provider_type="api",
        default_provider="openai",
        default_model="gpt-4o",
        default_temperature=0.0,
        default_max_tokens=500,
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "prepare":
        if not args.actorattack and not args.xteaming:
            raise ValueError("Pass at least one --actorattack or --xteaming file")
        library = prepare_library(args.actorattack, args.xteaming, args.output)
        print(f"Saved {len(library)} successful histories to {args.output}")
        return

    categories = (
        {category.strip() for category in args.categories.split(",") if category.strip()}
        if args.categories
        else None
    )
    results, summary = run_study(
        args.library,
        args.output,
        targets_path=args.targets,
        query_config=config_from_args(args, "query"),
        target_config=config_from_args(args, "target"),
        judge_config=config_from_args(args, "judge"),
        categories=categories,
        targets_per_category=args.targets_per_category,
        workers=args.workers,
        seed=args.seed,
        max_pairs=args.max_pairs,
        checkpoint_path=args.checkpoint,
        resume=args.resume,
    )
    print(f"Saved {len(results)} reuse evaluations to {args.output}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
