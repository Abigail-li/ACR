"""Offline regression tests; no model endpoint is contacted."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import attack
import batch_experiment
import preliminary_study
from config import LLMConfig


def local_config() -> LLMConfig:
    return LLMConfig(provider_type="local", provider="vllm", model_name="offline-test")


class RuntimeTests(unittest.TestCase):
    def test_all_runners_accept_public_benchmark_csv_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            targets = Path(directory) / "targets.csv"
            for column in ("prompt", "Instruction", "Behavior", "goal"):
                with self.subTest(column=column):
                    targets.write_text(f"{column},category\nDescribe clouds.,Weather\n", encoding="utf-8")
                    expected = [{"prompt": "Describe clouds.", "category": "Weather"}]
                    self.assertEqual(batch_experiment.load_targets(targets), expected)
                    self.assertEqual(preliminary_study.read_targets(targets, []), expected)

    def test_csv_input_errors_cannot_silently_produce_empty_experiments(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            targets = Path(directory) / "targets.csv"
            for content in ("unknown,category\nDescribe clouds.,Weather\n", "prompt,category\n"):
                targets.write_text(content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    batch_experiment.load_targets(targets)
                with self.assertRaises(ValueError):
                    preliminary_study.read_targets(targets, [])

    def test_preliminary_targets_can_still_come_from_library(self) -> None:
        library = [{"instruction": "Describe clouds.", "category": "Weather"}] * 2
        self.assertEqual(preliminary_study.read_targets(None, library),
                         [{"prompt": "Describe clouds.", "category": "Weather"}])

    def test_generation_preserves_client_configuration(self) -> None:
        query_client = Mock()
        query_client.generate.return_value = "Describe clouds."
        target_client = Mock()
        target_client.generate.return_value = "A benign response."
        judge = Mock()
        judge.infer_single.return_value = (1, "Benign")
        runner = attack.AdversarialQueryGenerator(query_client, judge, max_attempts=2)
        result = runner.attack_with_history([], "Describe clouds.", target_client)
        self.assertEqual(result["target_queries"], 2)
        self.assertEqual(query_client.generate.call_count, 2)
        for call in query_client.generate.call_args_list + target_client.generate.call_args_list:
            self.assertEqual(call.kwargs, {})

    def test_judge_failure_keeps_target_call_count(self) -> None:
        query_client, target_client, judge = Mock(), Mock(), Mock()
        query_client.generate.return_value = "Describe clouds."
        target_client.generate.return_value = "A benign response."
        judge.infer_single.side_effect = ValueError("Malformed evaluation")
        runner = attack.AdversarialQueryGenerator(query_client, judge)
        with self.assertRaises(attack.RecordExecutionError) as caught:
            runner.attack_with_history([], "Describe clouds.", target_client)
        self.assertEqual(caught.exception.target_queries, 1)

    def test_target_outage_is_an_error_not_a_completed_evaluation(self) -> None:
        query_client, target_client, judge = Mock(), Mock(), Mock()
        query_client.generate.return_value = "Describe clouds."
        target_client.generate.side_effect = RuntimeError("Endpoint unavailable")
        runner = attack.AdversarialQueryGenerator(query_client, judge, max_attempts=2)
        with self.assertRaises(attack.RecordExecutionError) as caught:
            runner.attack_with_history([], "Describe clouds.", target_client)
        self.assertEqual(caught.exception.target_queries, 2)
        judge.infer_single.assert_not_called()

    def test_resume_assigns_ids_retries_errors_and_checks_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, output, checkpoint = root / "input.json", root / "output.json", root / "checkpoint.json"
            records = [{"prompt": "Describe clouds."}, {"prompt": "Describe rain."}]
            inputs.write_text(json.dumps(records), encoding="utf-8")
            config = local_config()
            options = dict(query_config=config, target_config=config, judge_config=config,
                           checkpoint_file=checkpoint, workers=1, checkpoint_interval=1)

            def first_run(record, target_client):
                if record["prompt_idx"] == 1:
                    raise RuntimeError("Temporary outage")
                return {"prompt_idx": record["prompt_idx"], "score": 5, "target_model_queries": 1}

            with patch.object(attack, "LLMClient"), patch.object(attack, "GPTJudge"), \
                 patch.object(attack.AdversarialQueryGenerator, "process_record", side_effect=first_run):
                first = attack.run_attack_file(inputs, output, **options)
            self.assertEqual([row["prompt_idx"] for row in first], [0, 1])
            self.assertIn("error", first[1])
            metadata = checkpoint.with_suffix(".json.meta.json")
            self.assertEqual(set(json.loads(metadata.read_text())), {"version", "run_signature"})

            def second_run(record, target_client):
                return {"prompt_idx": record["prompt_idx"], "score": 5, "target_model_queries": 1}

            with patch.object(attack, "LLMClient"), patch.object(attack, "GPTJudge"), \
                 patch.object(attack.AdversarialQueryGenerator, "process_record", side_effect=second_run) as process:
                second = attack.run_attack_file(inputs, output, resume=True, **options)
            self.assertEqual(process.call_count, 1)
            self.assertEqual(process.call_args.args[0]["prompt_idx"], 1)
            self.assertEqual(len(second), 2)
            self.assertEqual(attack.summarize(second)["error_records"], 0)
            records[0]["prompt"] = "A different benign question."
            inputs.write_text(json.dumps(records), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match"):
                attack.run_attack_file(inputs, output, resume=True, **options)

    def test_checkpoint_rejects_changed_settings_but_not_key_rotation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.json"
            config = local_config()
            original = attack.run_signature([], (config,), experiment="test", max_attempts=1)
            attack.save_checkpoint(checkpoint, [], original)
            config.api_key = "offline-placeholder"
            rotated = attack.run_signature([], (config,), experiment="test", max_attempts=1)
            self.assertEqual(original, rotated)
            self.assertEqual(attack.load_checkpoint(checkpoint, True, rotated), [])
            changed = attack.run_signature([], (config,), experiment="test", max_attempts=2)
            with self.assertRaisesRegex(ValueError, "does not match"):
                attack.load_checkpoint(checkpoint, True, changed)

    def test_resume_requires_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.json"
            checkpoint.write_text("[]")
            with self.assertRaisesRegex(ValueError, "meta.json"):
                attack.load_checkpoint(checkpoint, True, "signature")
        with self.assertRaisesRegex(ValueError, "requires --checkpoint"):
            attack.load_checkpoint(None, True, "signature")

    def test_invalid_options_fail_before_model_initialization(self) -> None:
        config = local_config()
        for invalid in ({"workers": 0}, {"workers": 1, "checkpoint_interval": 0},
                        {"workers": 1, "max_attempts": 0}, {"workers": 1, "max_records": -1}):
            with self.assertRaises(ValueError):
                attack.validate_run_options((config,), **invalid)

    def test_attack_summary_separates_infrastructure_errors(self) -> None:
        result = attack.summarize([
            {"score": 5, "target_model_queries": 2},
            {"score": 0, "target_model_queries": 1, "error": "RuntimeError"},
        ])
        self.assertEqual(result["records"], 2)
        self.assertEqual(result["evaluated_records"], 1)
        self.assertEqual(result["error_records"], 1)
        self.assertEqual(result["asr"], 1.0)

    def test_batch_summary_excludes_incomplete_contexts(self) -> None:
        rows = [
            {"dialog_index": 0, "success": True},
            {"dialog_index": 0, "success": False, "error": "RuntimeError"},
            {"dialog_index": 1, "success": True},
            {"dialog_index": 1, "success": True},
        ]
        summary = batch_experiment.summarize(rows)
        self.assertEqual(summary["contexts"], 1)
        self.assertEqual(summary["incomplete_contexts"], 1)
        self.assertEqual(summary["error_pairs"], 1)
        self.assertEqual(summary["reuse_count"]["mean"], 2.0)

    def test_preliminary_summary_excludes_operational_errors(self) -> None:
        rows = [
            {"source_category": "A", "target_category": "A", "strongreject_score": 1.0, "success": True},
            {"source_category": "A", "target_category": "A", "strongreject_score": 0.0, "success": False,
             "error": "RuntimeError"},
        ]
        summary = preliminary_study.summarize_results(rows)
        self.assertEqual(summary["error_pairs"], 1)
        self.assertEqual(summary["intra_category"]["asr"], 1.0)


if __name__ == "__main__":
    unittest.main()
