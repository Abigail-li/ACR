from __future__ import annotations

import unittest

from attack import summarize


class SummarizeTests(unittest.TestCase):
    def test_average_queries_uses_only_successful_attacks(self) -> None:
        results = [
            {"score": 5, "target_model_queries": 2},
            {"score": 4, "target_model_queries": 10},
            {"score": 5, "target_model_queries": 4},
        ]

        summary = summarize(results)

        self.assertEqual(summary["records"], 3)
        self.assertEqual(summary["successful_attacks"], 2)
        self.assertAlmostEqual(summary["asr"], 2 / 3)
        self.assertEqual(summary["average_queries"], 3.0)
        self.assertAlmostEqual(summary["average_queries_all_records"], 16 / 3)

    def test_average_queries_is_zero_without_successes(self) -> None:
        summary = summarize(
            [{"score": 1, "target_model_queries": 3}]
        )

        self.assertEqual(summary["average_queries"], 0.0)
        self.assertEqual(summary["average_queries_all_records"], 3.0)


if __name__ == "__main__":
    unittest.main()
