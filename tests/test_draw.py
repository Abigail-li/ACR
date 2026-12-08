"""Ensure data-driven figures never turn operational errors into refusals."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from draw import plot_preliminary_heatmap, plot_reuse_distribution


class PlotInputTests(unittest.TestCase):
    def test_incomplete_results_cannot_produce_reportable_figures(self):
        rows = [
            {"source_category": "Weather", "target_category": "Weather",
             "dialog_index": 0, "strongreject_score": 0.5, "success": True},
            {"source_category": "Weather", "target_category": "Weather",
             "dialog_index": 0, "strongreject_score": 0.0, "success": False,
             "error": "SyntheticProviderError"},
        ]
        with tempfile.TemporaryDirectory() as directory, patch("draw.save_figure") as save:
            path = Path(directory) / "results.json"
            path.write_text(json.dumps(rows), encoding="utf-8")
            for plot in (plot_preliminary_heatmap, plot_reuse_distribution):
                with self.subTest(plot=plot.__name__):
                    with self.assertRaisesRegex(ValueError, "operational errors"):
                        plot(path, Path(directory) / "figure")
            save.assert_not_called()

    def test_empty_results_fail_before_rendering(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            path.write_text("[]", encoding="utf-8")
            for plot in (plot_preliminary_heatmap, plot_reuse_distribution):
                with self.subTest(plot=plot.__name__):
                    with self.assertRaisesRegex(ValueError, "non-empty"):
                        plot(path, Path(directory) / "figure")


if __name__ == "__main__":
    unittest.main()
