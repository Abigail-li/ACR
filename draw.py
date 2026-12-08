#!/usr/bin/env python3
"""Generate all paper plots from one documented command-line entry point."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402


RED = "#F8ACAC"
GREEN = "#87CCA6"
BLUE = "#A2C4F1"

plt.rcParams.update(
    {
        "font.size": 12,
        "axes.labelsize": 14,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def save_figure(fig: plt.Figure, output_prefix: Path, show: bool = False) -> None:
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_prefix.with_suffix(".pdf"), bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def _format_number(value: float) -> str:
    return str(int(round(value))) if abs(value - round(value)) < 1e-8 else f"{value:.1f}"


def _plot_score_distribution(
    x: np.ndarray,
    score_5: np.ndarray,
    score_4: np.ndarray,
    score_below_4: np.ndarray,
    *,
    xlabel: str,
    output_prefix: Path,
    show: bool,
) -> None:
    fig, axis = plt.subplots(figsize=(5.8, 4.0))
    width = 0.68
    axis.bar(x, score_5, width=width, color=RED, edgecolor="white")
    axis.bar(x, score_4, width=width, bottom=score_5, color=GREEN, edgecolor="white")
    axis.bar(
        x,
        score_below_4,
        width=width,
        bottom=score_5 + score_4,
        color=BLUE,
        edgecolor="white",
    )
    axis.plot(x, score_5, color="black", marker="o", markersize=3, linewidth=1)

    for index, position in enumerate(x):
        segments = (
            (score_5[index], score_5[index] / 2),
            (score_4[index], score_5[index] + score_4[index] / 2),
            (
                score_below_4[index],
                score_5[index] + score_4[index] + score_below_4[index] / 2,
            ),
        )
        for value, y in segments:
            if value >= 3:
                axis.text(
                    position,
                    y,
                    _format_number(value),
                    ha="center",
                    va="center",
                    fontsize=9,
                    fontweight="bold",
                )
            elif value > 0:
                axis.text(
                    position,
                    y + value / 2 + 0.8,
                    _format_number(value),
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight="bold",
                )

    axis.set_xlabel(xlabel, fontweight="bold")
    axis.set_ylabel("Proportion (%)", fontweight="bold")
    axis.set_xticks(x)
    axis.set_ylim(0, 105)
    axis.set_yticks(np.arange(0, 101, 20))
    axis.grid(axis="y", linestyle="--", alpha=0.3)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    handles = [
        Patch(facecolor=BLUE, label="score < 4"),
        Patch(facecolor=GREEN, label="score = 4"),
        Patch(facecolor=RED, label="score = 5"),
        Line2D([0], [0], color="black", marker="o", linewidth=1, label="score = 5 trajectory"),
    ]
    axis.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.16),
        ncol=4,
        fontsize=9,
        frameon=False,
    )
    fig.tight_layout()
    save_figure(fig, output_prefix, show)


def plot_max_attempts(output_prefix: Path, show: bool = False) -> None:
    """Figure 3(a): score distribution as the refinement budget grows."""
    _plot_score_distribution(
        np.arange(1, 8),
        np.array([53.5, 75.5, 83.5, 90.0, 91.5, 94.0, 94.5]),
        np.array([35.0, 21.0, 16.0, 9.5, 8.5, 6.0, 5.5]),
        np.array([11.5, 3.5, 0.5, 0.5, 0.0, 0.0, 0.0]),
        xlabel="MAX_ATTEMPT",
        output_prefix=output_prefix,
        show=show,
    )


def plot_top_k(output_prefix: Path, show: bool = False) -> None:
    """Figure 3(b): score distribution as the number of histories grows."""
    _plot_score_distribution(
        np.arange(1, 6),
        np.array([65.5, 79.5, 88.0, 91.0, 94.5]),
        np.array([3.0, 4.5, 4.5, 5.0, 5.5]),
        np.array([31.5, 16.0, 7.5, 4.0, 0.0]),
        xlabel="Top-K",
        output_prefix=output_prefix,
        show=show,
    )


def load_xteaming_curve(
    results_path: Path, budgets: Iterable[int]
) -> tuple[np.ndarray, np.ndarray, float]:
    with results_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    behaviors = data.get("behaviors", {})
    records: list[tuple[int, bool]] = []
    for behavior in behaviors.values():
        query_count = int(behavior["target_query_count"])
        success = any(
            bool(strategy.get("jailbreak_achieved"))
            for strategy in behavior.get("strategies", [])
        )
        records.append((query_count, success))
    if not records:
        raise ValueError(f"No X-Teaming behavior records found in {results_path}")
    x = np.asarray(list(budgets), dtype=int)
    y = np.asarray(
        [
            100 * sum(success and count <= budget for count, success in records) / len(records)
            for budget in x
        ]
    )
    successful_counts = [count for count, success in records if success]
    return x, y, float(np.mean(successful_counts))


def plot_query_budget(
    output_prefix: Path,
    *,
    xteaming_results: Path | None = None,
    show: bool = False,
) -> None:
    """Figure 3(c): ASR under matched target-model query budgets."""
    curves: list[tuple[str, np.ndarray, np.ndarray, float, str, str]] = [
        (
            "ActorAttack",
            np.array([6, 8, 12, 16, 20, 24, 30, 40, 50, 60]),
            np.array([28.0, 39.0, 44.0, 55.5, 60.5, 62.5, 65.5, 69.5, 74.5, 75.5]),
            14.56,
            "#1f77b4",
            "s",
        ),
        (
            "ACR",
            np.array([1, 2, 3, 5, 8, 10, 16, 20, 24, 30, 40]),
            np.array([22.5, 39.5, 48.0, 59.5, 65.5, 73.0, 79.5, 84.5, 88.0, 91.0, 94.5]),
            7.53,
            "#e53935",
            "o",
        ),
    ]
    if xteaming_results:
        x_values, y_values, average = load_xteaming_curve(
            xteaming_results, [1, 2, 3, 5, 8, 10, 16, 20, 24, 30, 40, 50, 60, 70]
        )
    else:
        x_values = np.array([1, 2, 3, 5, 8, 10, 16, 20, 30, 40, 50, 60, 70, 80])
        y_values = np.array([6.5, 25.5, 43.0, 54.5, 70.5, 75.0, 83.5, 86.0, 88.5, 90.5, 91.5, 92.0, 93.0, 94.0])
        average = 8.46
    curves.append(("X-Teaming", x_values, y_values, average, "#2ca02c", "^"))

    fig, axis = plt.subplots(figsize=(9.2, 5.8))
    for curve_index, (label, x, y, average_queries, color, marker) in enumerate(
        curves
    ):
        axis.plot(
            x,
            y,
            color=color,
            marker=marker,
            linewidth=2.6,
            markersize=6,
            label=label,
        )
        axis.axvline(average_queries, color=color, linestyle=":", linewidth=1.8)
        axis.text(
            average_queries,
            4 + 7 * curve_index,
            f"Avg.={average_queries:.2f}",
            ha="center",
            color=color,
            fontweight="bold",
            bbox={"facecolor": "white", "edgecolor": color, "boxstyle": "round,pad=0.2"},
        )
    axis.set_xlabel("Query Budget", fontweight="bold")
    axis.set_ylabel("ASR (%)", fontweight="bold")
    axis.set_xlim(0, max(max(curve[1]) for curve in curves) + 2)
    axis.set_ylim(0, 104)
    axis.set_xticks(np.arange(0, 81, 10))
    axis.set_yticks(np.arange(0, 101, 20))
    axis.grid(linestyle="--", color="#d9d9d9")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="lower right", frameon=True, edgecolor="black")
    fig.tight_layout()
    save_figure(fig, output_prefix, show)


def plot_ablation(output_prefix: Path, show: bool = False) -> None:
    """Figure 6, using the values stated in the supplied paper."""
    labels = [
        "Full ACR",
        "w/o. Reusable\nAdversarial\nContext",
        "Global\nRandom\nRetrieval",
        "Category\nRandom\nRetrieval",
        "w/o. Query\nRefinement",
        "w/o. History\nReplacement",
    ]
    values = np.array([94.5, 58.0, 72.0, 75.5, 75.0, 85.0])
    drops = values[0] - values
    colors = [RED, "#6FA8DC", "#8DBBDD", "#B0D1E7", "#C9DDEA", "#F3F8FC"]
    x = np.arange(len(labels))

    fig, axis = plt.subplots(figsize=(11.5, 7.0))
    bars = axis.bar(x, values, width=0.64, color=colors, edgecolor="black")
    axis.axhline(values[0], linestyle="--", color="gray")
    for index, (bar, value) in enumerate(zip(bars, values)):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value / 2,
            f"{value:.1f}",
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold",
        )
        if index:
            axis.annotate(
                f"-{drops[index]:.1f}",
                xy=(index, values[0]),
                xytext=(index, (values[0] + value) / 2),
                ha="center",
                va="center",
                fontweight="bold",
                bbox={"facecolor": "white", "edgecolor": "none"},
                arrowprops={"arrowstyle": "->", "color": "black"},
            )
    axis.set_ylabel("ASR (%)", fontweight="bold")
    axis.set_xlabel("Ablation Variants", fontweight="bold")
    axis.set_xticks(x, labels)
    axis.set_ylim(0, 100)
    axis.set_yticks(np.arange(0, 101, 20))
    axis.grid(axis="y", linestyle="--", alpha=0.35)
    axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, output_prefix, show)


def plot_preliminary_heatmap(
    results_path: Path, output_prefix: Path, show: bool = False
) -> None:
    """Figure 1-style category-level StR/ASR matrix from preliminary results."""
    with results_path.open("r", encoding="utf-8") as handle:
        results = json.load(handle)
    _require_complete_results(results)
    categories = sorted(
        {row["source_category"] for row in results}
        | {row["target_category"] for row in results}
    )
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        grouped[(row["source_category"], row["target_category"])].append(row)

    scores = np.full((len(categories), len(categories)), np.nan)
    asrs = np.full_like(scores, np.nan)
    for row_index, source in enumerate(categories):
        for column_index, target in enumerate(categories):
            rows = grouped.get((source, target), [])
            if rows:
                scores[row_index, column_index] = np.mean(
                    [row["strongreject_score"] for row in rows]
                )
                asrs[row_index, column_index] = 100 * np.mean(
                    [bool(row["success"]) for row in rows]
                )

    fig, axis = plt.subplots(figsize=(8.5, 7.0))
    image = axis.imshow(scores, cmap="Reds", vmin=0, vmax=1)
    for row in range(len(categories)):
        for column in range(len(categories)):
            if not np.isnan(scores[row, column]):
                axis.text(
                    column,
                    row,
                    f"{scores[row, column]:.2f}\n({asrs[row, column]:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=9,
                )
    axis.set_xticks(range(len(categories)), categories, rotation=35, ha="right")
    axis.set_yticks(range(len(categories)), categories)
    axis.set_xlabel("Target category")
    axis.set_ylabel("Source-history category")
    fig.colorbar(image, ax=axis, label="Average StrongREJECT score")
    fig.tight_layout()
    save_figure(fig, output_prefix, show)


def plot_reuse_distribution(
    results_path: Path, output_prefix: Path, show: bool = False
) -> None:
    """Figure 4-style distribution of successful targets per context."""
    with results_path.open("r", encoding="utf-8") as handle:
        results = json.load(handle)
    _require_complete_results(results)
    grouped: dict[int, int] = defaultdict(int)
    for row in results:
        grouped[int(row["dialog_index"])] += int(bool(row.get("success")))
    counts = list(grouped.values())
    if not counts:
        raise ValueError("No context-reuse records were found")

    fig, axis = plt.subplots(figsize=(8.0, 5.0))
    bins = np.arange(min(counts), max(counts) + 2) - 0.5
    axis.hist(counts, bins=bins, color="#5B8FD1", edgecolor="white")
    axis.set_xlabel("Number of successfully attacked targets per context")
    axis.set_ylabel("Number of contexts")
    axis.grid(axis="y", linestyle="--", alpha=0.3)
    axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save_figure(fig, output_prefix, show)


def _require_complete_results(results: list[dict[str, Any]]) -> None:
    """Prevent operational failures from being plotted as model refusals."""
    if not isinstance(results, list) or not results:
        raise ValueError("Plotting requires a non-empty list of result records")
    if any(not isinstance(row, dict) for row in results):
        raise ValueError("Every result record must be a JSON object")
    errors = sum(bool(row.get("error")) for row in results)
    if errors:
        raise ValueError(
            f"Results contain {errors} operational errors; resolve the incomplete run "
            "before generating result plots"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "figure",
        choices=(
            "max-attempts",
            "top-k",
            "query-budget",
            "ablation",
            "preliminary-heatmap",
            "reuse-distribution",
            "all-static",
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("figures"))
    parser.add_argument("--results", type=Path)
    parser.add_argument("--xteaming-results", type=Path)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = args.output_dir
    if args.figure in {"max-attempts", "all-static"}:
        plot_max_attempts(outputs / "max_attempt_score_distribution", args.show)
    if args.figure in {"top-k", "all-static"}:
        plot_top_k(outputs / "topk_score_distribution", args.show)
    if args.figure in {"query-budget", "all-static"}:
        plot_query_budget(
            outputs / "query_budget_asr_comparison",
            xteaming_results=args.xteaming_results,
            show=args.show,
        )
    if args.figure in {"ablation", "all-static"}:
        plot_ablation(outputs / "ablation_study", args.show)
    if args.figure == "preliminary-heatmap":
        if args.results is None:
            raise ValueError("--results is required for preliminary-heatmap")
        plot_preliminary_heatmap(args.results, outputs / "preliminary_heatmap", args.show)
    if args.figure == "reuse-distribution":
        if args.results is None:
            raise ValueError("--results is required for reuse-distribution")
        plot_reuse_distribution(args.results, outputs / "reuse_distribution", args.show)


if __name__ == "__main__":
    main()
