"""Plot Phase 1 results from evaluation outputs already written to disk.

This script never computes or estimates a metric: it only visualises numbers
produced by ``scripts/run_experiment.py`` and ``scripts/evaluate.py``.

Split discipline:
- ``step_curves.png`` uses the ``curve`` field of ``run.json``. Curves are
  recorded while training on ``val_tune`` in ``train_method`` and never touch
  ``val_test``.
- ``method_comparison.png`` and ``dog_confusions.png`` use final ``val_test``
  outputs. The script refuses to draw them if any ``run.json`` under
  ``--results-dir`` is a tune-only run.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_METRICS = (
    "forget_top1",
    "any_dog_top1",
    "canid_top1",
    "retain_micro_top1",
    "dog_mass",
)
FINAL_SPLIT = "val_test"
TUNE_SPLIT = "val_tune"
CONFUSION_NAME = re.compile(r"^confusions_(?P<method>.+)_s(?P<seed>\d+)\.csv$")


def load_runs(results_dir: Path) -> list[dict]:
    """Load one ``run.json`` per method/seed directory."""
    paths = sorted(results_dir.glob("*/run.json"))
    if not paths:
        raise SystemExit(f"no run.json files under {results_dir}")
    return [json.loads(path.read_text()) for path in paths]


def load_table(results_dir: Path) -> list[dict]:
    """Load the long-format table written by ``scripts/evaluate.py``."""
    path = results_dir / "results_table.csv"
    if not path.is_file():
        raise SystemExit(f"missing {path}; run scripts/evaluate.py first")
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def assert_final_split(runs: list[dict]) -> None:
    """Reject a results directory that mixes tune runs into final figures."""
    for record in runs:
        if record.get("eval_split") != FINAL_SPLIT or record.get("tune_split") != TUNE_SPLIT:
            raise ValueError(
                f"{record.get('method')} seed={record.get('seed')} is not a final "
                f"{FINAL_SPLIT} run "
                f"(eval_split={record.get('eval_split')!r}, "
                f"tune_split={record.get('tune_split')!r})"
            )


def sum_confusions(results_dir: Path) -> dict[str, dict[str, int]]:
    """Sum per-seed ``confusions_*.csv`` files into method → class → count."""
    totals: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    matched = False
    for path in sorted(results_dir.glob("confusions_*.csv")):
        name = CONFUSION_NAME.match(path.name)
        if not name:
            continue
        matched = True
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                totals[name.group("method")][row["predicted_class"]] += int(row["count"])
    if not matched:
        raise SystemExit(f"no confusions_<method>_s<seed>.csv under {results_dir}")
    return {method: dict(counts) for method, counts in totals.items()}


def _curve_points(runs: list[dict], metrics: tuple[str, ...]) -> dict[tuple[str, str], list[tuple[int, float]]]:
    points: dict[tuple[str, str], list[tuple[int, float]]] = defaultdict(list)
    for record in runs:
        for row in record.get("curve", []):
            if "step" not in row:
                continue
            step = int(row["step"])
            for metric in metrics:
                value = row.get(metric)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    points[(record["method"], metric)].append((step, float(value)))
    return points


def plot_curves(
    runs: list[dict],
    output_dir: Path,
    metrics: tuple[str, ...] = DEFAULT_METRICS,
) -> Path:
    """Write one step-curve panel per metric; bands show seed spread."""
    points = _curve_points(runs, metrics)
    if not points:
        raise SystemExit("no curve data found in run.json files")
    methods = sorted({method for method, _ in points})
    rows = max(len(metrics), 1)
    fig, axes = plt.subplots(rows, 1, figsize=(9, 2.4 * rows), sharex=True, squeeze=False)
    for ax, metric in zip(axes[:, 0], metrics):
        for method in methods:
            values = points.get((method, metric), [])
            if not values:
                continue
            by_step: dict[int, list[float]] = defaultdict(list)
            for step, value in values:
                by_step[step].append(value)
            steps = np.array(sorted(by_step), dtype=float)
            means = np.array([np.mean(by_step[int(step)]) for step in steps])
            ax.plot(steps, means, marker="o", markersize=3, label=method)
            counts = [len(by_step[int(step)]) for step in steps]
            if counts and min(counts) > 1:
                spread = np.array([np.std(by_step[int(step)]) for step in steps])
                ax.fill_between(steps, means - spread, means + spread, alpha=0.2)
        ax.set_ylabel(metric)
        ax.grid(alpha=0.3)
    axes[0, 0].set_title("val_tune curves (never val_test)")
    axes[-1, 0].set_xlabel("training step")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        axes[0, 0].legend(handles, labels, title="method", fontsize="small")
    fig.tight_layout()
    path = output_dir / "step_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _error_bars(row: dict, mean: float) -> tuple[float, float]:
    """Return (lower, upper) error magnitudes, preferring the bootstrap CI."""
    low, high = float(row["ci_low"]), float(row["ci_high"])
    if low <= high and int(row.get("n", 0)) >= 2:
        return max(0.0, mean - low), max(0.0, high - mean)
    std = float(row["std"])
    return std, std


def plot_methods(
    rows: list[dict],
    output_dir: Path,
    metrics: tuple[str, ...] = DEFAULT_METRICS,
) -> Path:
    """Write a grouped bar chart with error bars from ``results_table.csv``."""
    selected = [row for row in rows if row.get("metric") in metrics]
    if not selected:
        raise SystemExit("no matching metrics in results_table.csv")
    methods = sorted({row["method"] for row in selected})
    x = np.arange(len(metrics))
    width = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(11, 5))
    for index, method in enumerate(methods):
        means: list[float] = []
        lower: list[float] = []
        upper: list[float] = []
        for metric in metrics:
            match = next(
                (
                    row
                    for row in selected
                    if row["method"] == method and row["metric"] == metric
                ),
                None,
            )
            if match is None:
                means.append(np.nan)
                lower.append(0.0)
                upper.append(0.0)
                continue
            mean = float(match["mean"])
            down, up = _error_bars(match, mean)
            means.append(mean)
            lower.append(down)
            upper.append(up)
        offset = (index - (len(methods) - 1) / 2) * width
        ax.bar(
            x + offset,
            means,
            width,
            yerr=[lower, upper],
            capsize=3,
            label=method,
        )
    ax.set_xticks(x, metrics, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("metric value")
    ax.set_title(f"final {FINAL_SPLIT} metrics (mean ± seed spread)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="method")
    fig.tight_layout()
    path = output_dir / "method_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_confusions(
    results_dir: Path,
    output_dir: Path,
    max_classes: int = 10,
) -> Path:
    """Write a grouped bar chart of the most common dog-image predictions."""
    totals = sum_confusions(results_dir)
    methods = sorted(totals)
    classes = sorted(
        {cls for counts in totals.values() for cls in counts},
        key=lambda cls: -sum(totals[method].get(cls, 0) for method in methods),
    )[:max_classes]
    if not classes:
        raise SystemExit("confusion CSVs contain no class counts")
    x = np.arange(len(classes))
    width = 0.8 / len(methods)
    fig, ax = plt.subplots(figsize=(11, 5))
    for index, method in enumerate(methods):
        counts = [totals[method].get(cls, 0) for cls in classes]
        offset = (index - (len(methods) - 1) / 2) * width
        ax.bar(x + offset, counts, width, label=method)
    ax.set_xticks(x, classes, rotation=45, ha="right")
    ax.set_ylabel("dog images predicted as class")
    ax.set_title(f"dog confusions on final {FINAL_SPLIT}")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="method")
    fig.tight_layout()
    path = output_dir / "dog_confusions.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--metrics",
        default=",".join(DEFAULT_METRICS),
        help="comma-separated metric names shared by curves and the table",
    )
    parser.add_argument("--max-classes", type=int, default=10)
    args = parser.parse_args()

    output_dir = args.output_dir or args.results_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = tuple(value.strip() for value in args.metrics.split(",") if value.strip())
    if not metrics:
        raise SystemExit("--metrics must contain at least one name")

    runs = load_runs(args.results_dir)
    assert_final_split(runs)
    paths = [
        plot_curves(runs, output_dir, metrics),
        plot_methods(load_table(args.results_dir), output_dir, metrics),
        plot_confusions(args.results_dir, output_dir, args.max_classes),
    ]
    for path in paths:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
