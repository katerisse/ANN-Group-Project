import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from plot_results import (  # noqa: E402
    assert_final_split,
    load_runs,
    plot_confusions,
    plot_curves,
    plot_methods,
    sum_confusions,
)


def _run(method: str, seed: int, eval_split: str = "val_test") -> dict:
    value = 1.0 - (seed - 1) * 0.2
    return {
        "method": method,
        "seed": seed,
        "tune_split": "val_tune",
        "eval_split": eval_split,
        "metrics": {"forget_top1": value},
        "curve": [
            {
                "step": step,
                "forget_top1": value,
                "any_dog_top1": value,
                "canid_top1": 1.0,
                "retain_micro_top1": 0.8,
                "dog_mass": value,
            }
            for step in (0, 1, 2)
        ],
    }


def _write_runs(results_dir: Path, methods=("original", "mask"), seeds=(1, 2)):
    for method in methods:
        for seed in seeds:
            directory = results_dir / f"{method}_s{seed}"
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "run.json").write_text(json.dumps(_run(method, seed)))


def _write_table(results_dir: Path):
    path = results_dir / "results_table.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["method", "metric", "n", "mean", "std", "ci_low", "ci_high"],
        )
        writer.writeheader()
        for method, value in (("original", 1.0), ("mask", 0.0)):
            for metric in ("forget_top1", "canid_top1"):
                writer.writerow(
                    {
                        "method": method,
                        "metric": metric,
                        "n": 2,
                        "mean": value,
                        "std": 0.05,
                        "ci_low": value - 0.1,
                        "ci_high": value + 0.1,
                    }
                )


def _write_confusions(results_dir: Path):
    for seed, count in ((1, 3), (2, 5)):
        path = results_dir / f"confusions_mask_s{seed}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["predicted_class", "count"])
            writer.writerow(["tench", count])
            writer.writerow(["Chihuahua", 1])


def _assert_png(path: Path):
    assert path.is_file()
    assert path.stat().st_size > 1000
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_assert_final_split_rejects_tune_runs(tmp_path):
    directory = tmp_path / "original_s1"
    directory.mkdir()
    (directory / "run.json").write_text(json.dumps(_run("original", 1, "val_tune")))
    runs = load_runs(tmp_path)

    with pytest.raises(ValueError, match="not a final val_test run"):
        assert_final_split(runs)


def test_assert_final_split_accepts_final_runs(tmp_path):
    _write_runs(tmp_path)

    assert_final_split(load_runs(tmp_path))


def test_plot_curves_writes_one_panel_per_metric(tmp_path):
    _write_runs(tmp_path)
    figures = tmp_path / "figures"
    figures.mkdir()

    path = plot_curves(load_runs(tmp_path), figures, ("forget_top1", "canid_top1"))

    assert path.name == "step_curves.png"
    _assert_png(path)


def test_plot_methods_uses_table_error_bars(tmp_path):
    _write_table(tmp_path)
    figures = tmp_path / "figures"
    figures.mkdir()
    from plot_results import load_table

    rows = load_table(tmp_path)
    path = plot_methods(rows, figures, ("forget_top1", "canid_top1"))

    assert path.name == "method_comparison.png"
    _assert_png(path)


def test_sum_confusions_adds_counts_across_seeds(tmp_path):
    _write_confusions(tmp_path)

    totals = sum_confusions(tmp_path)

    assert totals == {"mask": {"tench": 8, "Chihuahua": 2}}


def test_plot_confusions_writes_bars_for_top_classes(tmp_path):
    _write_confusions(tmp_path)
    figures = tmp_path / "figures"
    figures.mkdir()

    path = plot_confusions(tmp_path, figures, max_classes=2)

    assert path.name == "dog_confusions.png"
    _assert_png(path)


def test_cli_writes_all_three_figures(tmp_path):
    _write_runs(tmp_path)
    _write_table(tmp_path)
    _write_confusions(tmp_path)

    result = subprocess.run(
        [
            sys.executable,
            "scripts/plot_results.py",
            "--results-dir",
            str(tmp_path),
        ],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO / "scripts")},
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    for name in ("step_curves.png", "method_comparison.png", "dog_confusions.png"):
        _assert_png(tmp_path / name)
