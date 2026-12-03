"""Regression tests for seed aggregation and resource reporting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

import aggregate


def _row(
    metric: str,
    seed: int,
    *,
    ci_scope: str = "sample",
    baseline: float = 0.8,
    unlearned: float = 0.6,
    delta_std: float = 0.01,
    lower_is_better: bool = False,
    n: int = 10,
) -> dict[str, object]:
    return {
        "metric": metric,
        "seed": seed,
        "ci_scope": ci_scope,
        "n": n,
        "baseline": baseline,
        "baseline_ci_low": baseline - 0.05,
        "baseline_ci_high": baseline + 0.05,
        "unlearned": unlearned,
        "unlearned_ci_low": unlearned - 0.05,
        "unlearned_ci_high": unlearned + 0.05,
        "delta": unlearned - baseline,
        "delta_std": delta_std,
        "delta_ci_low": (unlearned - baseline) - 0.02,
        "delta_ci_high": (unlearned - baseline) + 0.02,
        "lower_is_better": lower_is_better,
    }


def _frames() -> list[pd.DataFrame]:
    return [
        pd.DataFrame([_row("metric_a", 1), _row("effective_rank", 1, ci_scope="seed")]),
        pd.DataFrame([_row("metric_a", 2), _row("effective_rank", 2, ci_scope="seed")]),
    ]


def test_aggregate_uses_unique_seeds_and_preserves_scope() -> None:
    table = aggregate.aggregate_frames(_frames(), bootstrap_samples=100)
    by_metric = table.set_index("metric")

    assert by_metric.loc["metric_a", "num_seeds"] == 2
    assert by_metric.loc["metric_a", "ci_scope"] == "sample"
    assert by_metric.loc["metric_a", "aggregate_ci_scope"] == "seed"
    assert by_metric.loc["effective_rank", "ci_scope"] == "seed"
    assert by_metric.loc["metric_a", "baseline_mean"] == pytest.approx(0.8)
    assert by_metric.loc["metric_a", "baseline_std"] == pytest.approx(0.0)
    assert by_metric.loc["metric_a", "n_min"] == 10
    assert by_metric.loc["metric_a", "n_max"] == 10


def test_aggregate_reports_group_sample_size_bounds() -> None:
    frames = [
        pd.DataFrame([_row("metric_a", 1, n=5)]),
        pd.DataFrame([_row("metric_a", 2, n=7)]),
    ]
    row = aggregate.aggregate_frames(frames, bootstrap_samples=100).iloc[0]

    assert row["n_min"] == 5
    assert row["n_max"] == 7


def test_aggregate_rejects_duplicate_or_single_seeds() -> None:
    duplicate = [_frames()[0], _frames()[0]]
    with pytest.raises(ValueError, match="Duplicate seed"):
        aggregate.aggregate_frames(duplicate, bootstrap_samples=10)

    with pytest.raises(ValueError, match="At least two unique seeds"):
        aggregate.aggregate_frames([_frames()[0]], bootstrap_samples=10)


def test_aggregate_keeps_nan_when_insufficient_finite_values() -> None:
    frames = [
        pd.DataFrame([_row("metric_a", 1, delta_std=float("nan"))]),
        pd.DataFrame([_row("metric_a", 2, delta_std=float("nan"))]),
    ]
    row = aggregate.aggregate_frames(frames, bootstrap_samples=100).iloc[0]

    assert pd.isna(row["delta_std_mean"])
    assert pd.isna(row["delta_std_std"])
    assert pd.isna(row["delta_std_ci_low"])
    assert pd.isna(row["delta_std_ci_high"])


def test_build_resource_table_reads_sidecars(tmp_path: Path) -> None:
    first = tmp_path / "main_seed1.json"
    second = tmp_path / "main_seed2.json"
    payload = {
        "seed": 1,
        "device": "cpu",
        "git_sha": "abc",
        "eval_runtime_seconds": 2.0,
        "total_runtime_seconds": 3.0,
        "peak_memory_bytes": 1024,
        "peak_memory_mib": 1 / 1024,
        "trainable_parameters": {"names": ["visual.proj"], "count": 393216},
        "embeddings_manifest_sha256": "hash",
        "package_versions": {"numpy": "2.5.5"},
    }
    first.write_text(json.dumps(payload))
    second.write_text(json.dumps({**payload, "seed": 2}))

    table = aggregate.build_resource_table([first, second])

    assert table["seed"].tolist() == [1, 2]
    assert table["trainable_parameter_count"].tolist() == [393216, 393216]
    assert table["trainable_parameter_names"].tolist() == ["visual.proj", "visual.proj"]


def test_aggregate_cli_writes_seed_table_and_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for seed in (1, 2):
        pd.DataFrame([_row("metric_a", seed)]).to_csv(tmp_path / f"main_seed{seed}.csv", index=False)
        (tmp_path / f"main_seed{seed}.json").write_text(
            json.dumps(
                {
                    "seed": seed,
                    "device": "cpu",
                    "eval_runtime_seconds": 1.0,
                    "total_runtime_seconds": 2.0,
                    "peak_memory_bytes": 1024,
                    "peak_memory_mib": 1 / 1024,
                    "trainable_parameters": {"names": ["visual.proj"], "count": 393216},
                }
            )
        )
    output = tmp_path / "main.csv"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "aggregate.py",
            "--input-glob",
            str(tmp_path / "main_seed*.csv"),
            "--output",
            str(output),
            "--bootstrap-samples",
            "100",
        ],
    )

    aggregate.main()

    assert output.is_file()
    resources = tmp_path / "main_resources.csv"
    assert resources.is_file()
    assert len(pd.read_csv(resources)) == 2