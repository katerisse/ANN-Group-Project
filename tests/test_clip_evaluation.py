"""Regression tests for baseline vs unlearned CLIP evaluation rows."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from clip_unlearning.config import BaseConfig
from clip_unlearning.evaluation import (
    EvalContext,
    compute_evaluation_rows,
    group_test_sample_sizes,
)
from clip_unlearning.probes import ProbeBundle, fit_binary_probe, fit_retain_probe

OTHER_LABELS = (0, 1, 3, 5, 8)
CANID_LABELS = (6, 7)
DOG_LABELS = (2, 4)
RETAIN_LABELS = tuple(sorted(OTHER_LABELS + CANID_LABELS))


def _synthetic_context() -> EvalContext:
    """Build separable dog/canid/other labels with tune and test rows."""
    rng = np.random.default_rng(0)
    all_labels = sorted(RETAIN_LABELS + DOG_LABELS)
    dimension = len(all_labels)
    group_by_label = {
        label: (
            "dog"
            if label in DOG_LABELS
            else "canid"
            if label in CANID_LABELS
            else "other"
        )
        for label in all_labels
    }
    centroid_by_label = {
        label: np.eye(dimension)[index] * 5.0
        for index, label in enumerate(all_labels)
    }

    baseline: list[np.ndarray] = []
    unlearned: list[np.ndarray] = []
    splits: list[str] = []
    groups: list[str] = []
    class_idx: list[int] = []

    def add(split: str, label: int, count: int) -> None:
        for _ in range(count):
            embedding = centroid_by_label[label] + rng.normal(scale=0.01, size=dimension)
            baseline.append(embedding)
            unlearned.append(embedding.copy())
            splits.append(split)
            groups.append(group_by_label[label])
            class_idx.append(label)

    for label in all_labels:
        add("tune", label, 5)
        add("test", label, 3)

    baseline_array = np.asarray(baseline)
    unlearned_array = np.asarray(unlearned)
    splits_array = np.asarray(splits)
    groups_array = np.asarray(groups)
    class_idx_array = np.asarray(class_idx)

    tune = splits_array == "tune"
    retain_tune = tune & (groups_array != "dog")
    probes = ProbeBundle(
        dog=fit_binary_probe(
            baseline_array[tune],
            (groups_array[tune] == "dog").astype(int),
            seed=0,
        ),
        retain=fit_retain_probe(
            baseline_array[retain_tune],
            class_idx_array[retain_tune],
            seed=0,
        ),
    )

    config = BaseConfig.from_toml(
        Path(__file__).resolve().parents[1] / "configs" / "base.toml"
    )
    return EvalContext(
        baseline=baseline_array,
        unlearned=unlearned_array,
        splits=splits_array,
        groups=groups_array,
        class_idx=class_idx_array,
        probes=probes,
        dog_text=np.eye(dimension)[0],
        other_text=np.eye(dimension)[1],
        logit_scale=1.0,
        config=config,
        seed=0,
        n_boot=50,
        relative_paths=np.array([f"row-{index}" for index in range(len(baseline))]),
    )


def test_retain_topk_maps_probe_columns_to_class_labels() -> None:
    rows = {row["metric"]: row for row in compute_evaluation_rows(_synthetic_context())}

    for metric in ("retain_top1_fresh_probe", "retain_top5_fresh_probe"):
        assert rows[metric]["baseline"] == pytest.approx(1.0)
        assert rows[metric]["unlearned"] == pytest.approx(1.0)


def test_retain_drift_is_lower_is_better() -> None:
    rows = {row["metric"]: row for row in compute_evaluation_rows(_synthetic_context())}

    assert rows["embedding_drift_retain"]["lower_is_better"] is True
    assert rows["embedding_drift_dog"]["lower_is_better"] is False


def test_headline_rows_use_sample_scope_and_fresh_tpr() -> None:
    rows = {row["metric"]: row for row in compute_evaluation_rows(_synthetic_context())}

    fresh_tpr = rows["fresh_dog_probe_tpr_at_fpr_1pct"]
    assert fresh_tpr["ci_scope"] == "sample"
    assert fresh_tpr["n"] > 1
    assert np.isfinite(fresh_tpr["baseline"])
    assert np.isfinite(fresh_tpr["unlearned"])

    for metric in (
        "frozen_dog_probe_auc",
        "frozen_dog_probe_tpr_at_fpr_1pct",
        "retain_top1_fresh_probe",
        "retrieval_R1",
        "embedding_drift_retain",
    ):
        assert rows[metric]["ci_scope"] == "sample"
        assert rows[metric]["n"] > 1


def test_effective_rank_has_seed_scope_only() -> None:
    row = {row["metric"]: row for row in compute_evaluation_rows(_synthetic_context())}[
        "effective_rank_test"
    ]

    assert row["ci_scope"] == "seed"
    assert row["n"] == 0
    assert np.isnan(row["baseline_ci_low"])
    assert np.isnan(row["baseline_ci_high"])
    assert np.isnan(row["unlearned_ci_low"])
    assert np.isnan(row["unlearned_ci_high"])
    assert np.isnan(row["delta_std"])
    assert np.isnan(row["delta_ci_low"])
    assert np.isnan(row["delta_ci_high"])


def test_evaluation_guards_reject_misaligned_arrays() -> None:
    context = _synthetic_context()

    with pytest.raises(ValueError, match="inconsistent lengths"):
        compute_evaluation_rows(replace(context, splits=context.splits[:-1]))

    with pytest.raises(ValueError, match="populated 'test' split"):
        compute_evaluation_rows(
            replace(context, splits=np.where(context.splits == "test", "tune", context.splits))
        )

    with pytest.raises(ValueError, match="duplicate evaluation rows"):
        compute_evaluation_rows(
            replace(context, relative_paths=np.array(["same"] * len(context.baseline)))
        )

    groups = context.groups.copy()
    groups[np.where(context.class_idx == RETAIN_LABELS[0])[0][0]] = "dog"
    with pytest.raises(ValueError, match="multiple groups"):
        compute_evaluation_rows(replace(context, groups=groups))


def test_group_rows_report_sample_sizes_and_paired_cis() -> None:
    context = _synthetic_context()
    rows = {row["metric"]: row for row in compute_evaluation_rows(context)}
    expected_sizes = group_test_sample_sizes(context.splits, context.groups)

    assert expected_sizes["dog"] > 0
    assert expected_sizes["canid"] > 0
    assert expected_sizes["other"] > 0
    assert sum(expected_sizes.values()) == int((context.splits == "test").sum())

    # Overall rows are preserved.
    for metric in (
        "fresh_dog_probe_auc",
        "fresh_dog_probe_tpr_at_fpr_1pct",
        "retain_top1_fresh_probe",
        "retrieval_R1",
        "embedding_drift_retain",
        "effective_rank_test",
    ):
        assert metric in rows

    for group, size in expected_sizes.items():
        for metric in (
            f"fresh_dog_probe_accuracy_{group}",
            f"zero_shot_dog_probability_mean_{group}",
            f"zero_shot_dog_rank_mean_{group}",
            f"retrieval_R1_{group}",
            f"retrieval_R5_{group}",
        ):
            assert rows[metric]["n"] == size
            assert rows[metric]["ci_scope"] == "sample"
            assert np.isfinite(rows[metric]["unlearned"])
            assert np.isfinite(rows[metric]["unlearned_ci_low"])
            assert np.isfinite(rows[metric]["unlearned_ci_high"])
        assert rows[f"embedding_drift_{group}"]["n"] == size
        assert rows[f"embedding_drift_{group}"]["ci_scope"] == "sample"

    for group in ("canid", "other"):
        assert rows[f"retain_top1_accuracy_{group}"]["n"] == expected_sizes[group]
        assert rows[f"retain_top1_accuracy_{group}"]["ci_scope"] == "sample"
        assert np.isfinite(rows[f"retain_top1_accuracy_{group}"]["unlearned"])

    assert "retain_top1_accuracy_dog" not in rows


def test_group_drift_isolates_only_the_perturbed_test_group() -> None:
    context = _synthetic_context()
    unlearned = context.unlearned.copy()
    dog_test = (context.splits == "test") & (context.groups == "dog")
    unlearned[dog_test] *= -1.0

    rows = {
        row["metric"]: row
        for row in compute_evaluation_rows(replace(context, unlearned=unlearned))
    }

    assert rows["embedding_drift_dog"]["unlearned"] > 0.5
    assert rows["embedding_drift_canid"]["unlearned"] == pytest.approx(0.0, abs=1e-12)
    assert rows["embedding_drift_other"]["unlearned"] == pytest.approx(0.0, abs=1e-12)


def test_absent_group_rows_report_zero_samples_and_nan() -> None:
    context = _synthetic_context()
    groups = np.where(context.groups == "canid", "other", context.groups)
    rows = {
        row["metric"]: row
        for row in compute_evaluation_rows(replace(context, groups=groups))
    }

    assert group_test_sample_sizes(context.splits, groups)["canid"] == 0
    for metric in (
        "fresh_dog_probe_accuracy_canid",
        "zero_shot_dog_probability_mean_canid",
        "zero_shot_dog_rank_mean_canid",
        "retrieval_R1_canid",
        "embedding_drift_canid",
        "retain_top1_accuracy_canid",
    ):
        assert rows[metric]["n"] == 0
        assert np.isnan(rows[metric]["unlearned"])
