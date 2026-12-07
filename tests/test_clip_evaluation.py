"""Regression tests for baseline vs unlearned CLIP evaluation rows."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from clip_unlearning.config import BaseConfig
from clip_unlearning.evaluation import EvalContext, compute_evaluation_rows
from clip_unlearning.probes import ProbeBundle, fit_binary_probe, fit_retain_probe

RETAIN_LABELS = (0, 1, 3, 5, 8)
DOG_LABELS = (2, 4)


def _synthetic_context() -> EvalContext:
    """Build separable, non-contiguous class labels with tune and test rows."""
    rng = np.random.default_rng(0)
    all_labels = sorted(RETAIN_LABELS + DOG_LABELS)
    group_by_label = {
        label: ("dog" if label in DOG_LABELS else "other") for label in all_labels
    }
    centroid_by_label = {
        label: np.eye(len(all_labels), 8)[index] * 5.0
        for index, label in enumerate(all_labels)
    }

    baseline: list[np.ndarray] = []
    unlearned: list[np.ndarray] = []
    splits: list[str] = []
    groups: list[str] = []
    class_idx: list[int] = []

    def add(split: str, label: int, count: int) -> None:
        for _ in range(count):
            embedding = centroid_by_label[label] + rng.normal(scale=0.01, size=8)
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
        dog_text=np.eye(8)[0],
        other_text=np.eye(8)[1],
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
