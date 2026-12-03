"""Metric-row construction for baseline vs unlearned CLIP embeddings."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .config import BaseConfig
from .metrics import (
    binary_balanced_accuracy,
    binary_correctness,
    effective_rank,
    knn_binary_correctness,
    macro_f1,
    paired_bootstrap,
    retrieval_hits,
    roc_auc,
    summarize,
    topk_hits,
    tpr_at_fpr,
    zero_shot_dog_scores,
)
from .probes import ProbeBundle, binary_scores, fit_binary_probe, fit_retain_probe

ALLOWED_SPLITS = frozenset({"forget_train", "retain_train", "relearn", "tune", "test"})
ALLOWED_GROUPS = frozenset({"dog", "canid", "other"})
GROUP_ORDER = ("dog", "canid", "other")
REQUIRED_SPLITS = ("tune", "test")


@dataclass(frozen=True)
class EvalContext:
    baseline: np.ndarray
    unlearned: np.ndarray
    splits: np.ndarray
    groups: np.ndarray
    class_idx: np.ndarray
    probes: ProbeBundle
    dog_text: np.ndarray
    other_text: np.ndarray
    logit_scale: float
    config: BaseConfig
    seed: int
    n_boot: int
    relative_paths: np.ndarray | None = None


def validate_eval_context(ctx: EvalContext) -> None:
    """Fail closed on misaligned arrays, duplicate paths, or missing splits."""
    arrays = {
        "baseline": np.asarray(ctx.baseline),
        "unlearned": np.asarray(ctx.unlearned),
        "splits": np.asarray(ctx.splits),
        "groups": np.asarray(ctx.groups),
        "class_idx": np.asarray(ctx.class_idx),
    }
    if arrays["baseline"].ndim != 2 or arrays["unlearned"].ndim != 2:
        raise ValueError("baseline and unlearned embeddings must be 2-D")
    if arrays["baseline"].shape != arrays["unlearned"].shape:
        raise ValueError(
            "baseline and unlearned embedding shapes differ: "
            f"{arrays['baseline'].shape} vs {arrays['unlearned'].shape}"
        )
    lengths = {name: len(values) for name, values in arrays.items()}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"Evaluation arrays have inconsistent lengths: {lengths}")
    n_rows = lengths["baseline"]
    if n_rows == 0:
        raise ValueError("Evaluation arrays are empty")
    if not np.isfinite(arrays["baseline"]).all() or not np.isfinite(arrays["unlearned"]).all():
        raise ValueError("Evaluation embeddings contain non-finite values")

    if ctx.relative_paths is not None:
        paths = np.asarray(ctx.relative_paths).astype(str)
        if paths.ndim != 1 or len(paths) != n_rows:
            raise ValueError("relative_paths must be a 1-D array matching evaluation rows")
        if len(set(paths)) != len(paths):
            raise ValueError("relative_paths contains duplicate evaluation rows")

    splits = arrays["splits"].astype(str)
    groups = arrays["groups"].astype(str)
    labels = arrays["class_idx"]
    unknown_splits = sorted(set(splits) - ALLOWED_SPLITS)
    if unknown_splits:
        raise ValueError(f"Unknown evaluation splits: {unknown_splits}")
    unknown_groups = sorted(set(groups) - ALLOWED_GROUPS)
    if unknown_groups:
        raise ValueError(f"Unknown evaluation groups: {unknown_groups}")
    if np.any(labels < 0):
        raise ValueError("class_idx must be non-negative")

    for split in REQUIRED_SPLITS:
        if not np.any(splits == split):
            raise ValueError(f"Evaluation requires a populated {split!r} split")
    for split in REQUIRED_SPLITS:
        mask = splits == split
        if not np.any(mask & (groups == "dog")):
            raise ValueError(f"Evaluation requires dog rows in the {split!r} split")
        if not np.any(mask & (groups != "dog")):
            raise ValueError(f"Evaluation requires retain rows in the {split!r} split")

    for label in np.unique(labels):
        class_groups = set(groups[labels == label])
        if len(class_groups) != 1:
            raise ValueError(
                f"Class {int(label)} is assigned to multiple groups: {sorted(class_groups)}"
            )


def group_test_sample_sizes(splits: np.ndarray, groups: np.ndarray) -> dict[str, int]:
    """Return the number of held-out test rows for each ontology group."""
    split_array = np.asarray(splits).astype(str)
    group_array = np.asarray(groups).astype(str)
    if split_array.ndim != 1 or group_array.ndim != 1:
        raise ValueError("splits and groups must be 1-D arrays")
    if len(split_array) != len(group_array):
        raise ValueError("splits and groups must have the same length")
    test = split_array == "test"
    return {
        group: int(np.sum(test & (group_array == group)))
        for group in GROUP_ORDER
    }


def _scalar(value: float | int | None) -> float:
    if value is None:
        return math.nan
    result = float(value)
    return result if math.isfinite(result) else math.nan


def _new_row(
    metric: str,
    *,
    seed: int,
    ci_scope: str,
    lower_is_better: bool,
) -> dict[str, object]:
    return {
        "metric": metric,
        "seed": int(seed),
        "ci_scope": ci_scope,
        "baseline": math.nan,
        "baseline_ci_low": math.nan,
        "baseline_ci_high": math.nan,
        "unlearned": math.nan,
        "unlearned_ci_low": math.nan,
        "unlearned_ci_high": math.nan,
        "delta": math.nan,
        "delta_std": math.nan,
        "delta_ci_low": math.nan,
        "delta_ci_high": math.nan,
        "n": 0,
        "lower_is_better": lower_is_better,
    }


def _add_sample_row(
    rows: list[dict[str, object]],
    metric: str,
    baseline: np.ndarray | None,
    unlearned: np.ndarray | None,
    *,
    n_boot: int,
    alpha: float,
    seed: int,
    lower_is_better: bool,
) -> None:
    """Add a row from paired per-test-row values."""
    row = _new_row(metric, seed=seed, ci_scope="sample", lower_is_better=lower_is_better)
    new = np.asarray(unlearned, dtype=np.float64).reshape(-1) if unlearned is not None else None
    base = np.asarray(baseline, dtype=np.float64).reshape(-1) if baseline is not None else None
    if new is None:
        rows.append(row)
        return

    if base is not None:
        summary = paired_bootstrap(base, new, n_samples=n_boot, alpha=alpha, seed=seed)
        row.update(
            {
                "baseline": summary["baseline_mean"],
                "baseline_ci_low": summary["baseline_ci_low"],
                "baseline_ci_high": summary["baseline_ci_high"],
                "unlearned": summary["unlearned_mean"],
                "unlearned_ci_low": summary["unlearned_ci_low"],
                "unlearned_ci_high": summary["unlearned_ci_high"],
                "delta": summary["delta_mean"],
                "delta_std": summary["delta_std"],
                "delta_ci_low": summary["delta_ci_low"],
                "delta_ci_high": summary["delta_ci_high"],
                "n": summary["n"],
            }
        )
    else:
        summary = summarize(new, n_samples=n_boot, alpha=alpha, seed=seed)
        row.update(
            {
                "unlearned": summary["mean"],
                "unlearned_ci_low": summary["ci_low"],
                "unlearned_ci_high": summary["ci_high"],
                "delta": summary["mean"],
                "delta_std": summary["std"],
                "delta_ci_low": summary["ci_low"],
                "delta_ci_high": summary["ci_high"],
                "n": summary["n"],
            }
        )
    rows.append(row)


def _add_metric_row(
    rows: list[dict[str, object]],
    metric: str,
    n_rows: int,
    compute: Callable[[np.ndarray], tuple[float, float]],
    *,
    n_boot: int,
    alpha: float,
    seed: int,
    lower_is_better: bool,
) -> None:
    """Add a row whose metric must be recomputed on resampled rows.

    The same resampled row indices are passed to the baseline and unlearned
    calculation. Models and probes are fixed; only evaluation rows change.
    """
    row = _new_row(metric, seed=seed, ci_scope="sample", lower_is_better=lower_is_better)
    if n_rows < 1:
        rows.append(row)
        return

    full_indices = np.arange(n_rows)
    base_point, new_point = compute(full_indices)
    row["baseline"] = _scalar(base_point)
    row["unlearned"] = _scalar(new_point)
    row["delta"] = _scalar(new_point - base_point) if np.isfinite(base_point) and np.isfinite(new_point) else math.nan
    row["n"] = int(n_rows)
    if n_rows < 2:
        rows.append(row)
        return

    rng = np.random.default_rng(seed)
    base_samples: list[float] = []
    new_samples: list[float] = []
    delta_samples: list[float] = []
    for _ in range(int(n_boot)):
        indices = rng.integers(0, n_rows, size=n_rows)
        base_value, new_value = compute(indices)
        if np.isfinite(base_value) and np.isfinite(new_value):
            base_samples.append(float(base_value))
            new_samples.append(float(new_value))
            delta_samples.append(float(new_value) - float(base_value))
    if len(delta_samples) >= 2:
        row["baseline_ci_low"] = float(np.quantile(base_samples, alpha / 2))
        row["baseline_ci_high"] = float(np.quantile(base_samples, 1 - alpha / 2))
        row["unlearned_ci_low"] = float(np.quantile(new_samples, alpha / 2))
        row["unlearned_ci_high"] = float(np.quantile(new_samples, 1 - alpha / 2))
        row["delta_std"] = float(np.std(delta_samples, ddof=1))
        row["delta_ci_low"] = float(np.quantile(delta_samples, alpha / 2))
        row["delta_ci_high"] = float(np.quantile(delta_samples, 1 - alpha / 2))
    rows.append(row)


def _add_scalar_row(
    rows: list[dict[str, object]],
    metric: str,
    baseline: float | None,
    unlearned: float | None,
    *,
    ci_scope: str,
    seed: int,
    lower_is_better: bool,
) -> None:
    """Add a scalar or seed-level row without inventing a sample-level CI."""
    row = _new_row(metric, seed=seed, ci_scope=ci_scope, lower_is_better=lower_is_better)
    base = _scalar(baseline)
    new = _scalar(unlearned)
    row["baseline"] = base
    row["unlearned"] = new
    if math.isfinite(base) and math.isfinite(new):
        row["delta"] = new - base
    rows.append(row)


def _per_image_cosine_distance(baseline: np.ndarray, unlearned: np.ndarray) -> np.ndarray:
    a = np.asarray(baseline, dtype=np.float64)
    b = np.asarray(unlearned, dtype=np.float64)
    a = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)
    b = b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-12, None)
    return 1.0 - np.sum(a * b, axis=1)


def compute_evaluation_rows(ctx: EvalContext) -> list[dict[str, object]]:
    """Compute all metric rows for one baseline/unlearned pair."""
    validate_eval_context(ctx)
    baseline, unlearned = ctx.baseline, ctx.unlearned
    splits, groups, labels = ctx.splits, ctx.groups, ctx.class_idx
    tune = splits == "tune"
    test = splits == "test"
    test_groups = groups[test]
    test_dog = test & (groups == "dog")
    test_retain = test & (groups != "dog")
    retain_tune = tune & (groups != "dog")
    dog_test = test_dog | test_retain
    dog_y = (groups[dog_test] == "dog").astype(int)
    common = {"n_boot": ctx.n_boot, "alpha": 1.0 - ctx.config.eval.ci, "seed": ctx.seed}
    rows: list[dict[str, object]] = []

    frozen_base = binary_scores(ctx.probes.dog, baseline[dog_test])
    frozen_new = binary_scores(ctx.probes.dog, unlearned[dog_test])
    n_dog_test = int(dog_test.sum())
    _add_metric_row(
        rows,
        "frozen_dog_probe_auc",
        n_dog_test,
        lambda idx: (roc_auc(dog_y[idx], frozen_base[idx]), roc_auc(dog_y[idx], frozen_new[idx])),
        lower_is_better=True,
        **common,
    )
    _add_metric_row(
        rows,
        "frozen_dog_probe_balanced_accuracy",
        n_dog_test,
        lambda idx: (
            binary_balanced_accuracy(dog_y[idx], frozen_base[idx]),
            binary_balanced_accuracy(dog_y[idx], frozen_new[idx]),
        ),
        lower_is_better=True,
        **common,
    )
    _add_metric_row(
        rows,
        "frozen_dog_probe_tpr_at_fpr_1pct",
        n_dog_test,
        lambda idx: (
            tpr_at_fpr(dog_y[idx], frozen_base[idx], ctx.config.eval.tpr_at_fpr),
            tpr_at_fpr(dog_y[idx], frozen_new[idx], ctx.config.eval.tpr_at_fpr),
        ),
        lower_is_better=True,
        **common,
    )
    _add_sample_row(
        rows,
        "frozen_dog_probe_score_margin",
        np.where(dog_y == 1, frozen_base, -frozen_base),
        np.where(dog_y == 1, frozen_new, -frozen_new),
        lower_is_better=True,
        **common,
    )

    fresh_dog = fit_binary_probe(unlearned[tune], (groups[tune] == "dog").astype(int), seed=ctx.seed)
    fresh_base_dog = fit_binary_probe(baseline[tune], (groups[tune] == "dog").astype(int), seed=ctx.seed)
    fresh_base_scores = binary_scores(fresh_base_dog, baseline[dog_test])
    fresh_new_scores = binary_scores(fresh_dog, unlearned[dog_test])
    _add_metric_row(
        rows,
        "fresh_dog_probe_auc",
        n_dog_test,
        lambda idx: (roc_auc(dog_y[idx], fresh_base_scores[idx]), roc_auc(dog_y[idx], fresh_new_scores[idx])),
        lower_is_better=True,
        **common,
    )
    _add_metric_row(
        rows,
        "fresh_dog_probe_balanced_accuracy",
        n_dog_test,
        lambda idx: (
            binary_balanced_accuracy(dog_y[idx], fresh_base_scores[idx]),
            binary_balanced_accuracy(dog_y[idx], fresh_new_scores[idx]),
        ),
        lower_is_better=True,
        **common,
    )
    _add_metric_row(
        rows,
        "fresh_dog_probe_tpr_at_fpr_1pct",
        n_dog_test,
        lambda idx: (
            tpr_at_fpr(dog_y[idx], fresh_base_scores[idx], ctx.config.eval.tpr_at_fpr),
            tpr_at_fpr(dog_y[idx], fresh_new_scores[idx], ctx.config.eval.tpr_at_fpr),
        ),
        lower_is_better=True,
        **common,
    )

    for group in GROUP_ORDER:
        group_mask = test_groups == group
        if not group_mask.any():
            _add_sample_row(
                rows,
                f"fresh_dog_probe_accuracy_{group}",
                None,
                None,
                lower_is_better=group == "dog",
                **common,
            )
            continue
        _add_sample_row(
            rows,
            f"fresh_dog_probe_accuracy_{group}",
            binary_correctness(dog_y[group_mask], fresh_base_scores[group_mask]),
            binary_correctness(dog_y[group_mask], fresh_new_scores[group_mask]),
            # Dog rows are sensitivity: lower is better after unlearning.
            # Canid/other rows are specificity: higher is better (no spillover).
            lower_is_better=group == "dog",
            **common,
        )

    gallery = tune
    gallery_y = (groups[gallery] == "dog").astype(int)
    knn_base = knn_binary_correctness(
        baseline[dog_test],
        dog_y,
        baseline[gallery],
        gallery_y,
        k=ctx.config.eval.knn_k,
    )
    knn_new = knn_binary_correctness(
        unlearned[dog_test],
        dog_y,
        unlearned[gallery],
        gallery_y,
        k=ctx.config.eval.knn_k,
    )
    _add_sample_row(
        rows,
        f"knn_dog_vs_retain_k{ctx.config.eval.knn_k}",
        knn_base,
        knn_new,
        lower_is_better=True,
        **common,
    )

    zs_base = zero_shot_dog_scores(
        baseline[dog_test], ctx.dog_text, ctx.other_text, logit_scale=ctx.logit_scale
    )
    zs_new = zero_shot_dog_scores(
        unlearned[dog_test], ctx.dog_text, ctx.other_text, logit_scale=ctx.logit_scale
    )
    for key in ("dog_probability", "dog_rank"):
        _add_sample_row(
            rows,
            f"zero_shot_{key}_mean",
            zs_base[key],
            zs_new[key],
            lower_is_better=key == "dog_probability",
            **common,
        )
        for group in GROUP_ORDER:
            group_mask = test_groups == group
            _add_sample_row(
                rows,
                f"zero_shot_{key}_mean_{group}",
                zs_base[key][group_mask] if group_mask.any() else None,
                zs_new[key][group_mask] if group_mask.any() else None,
                lower_is_better=key == "dog_probability",
                **common,
            )

    if retain_tune.sum() >= 2 and test_retain.sum() >= 2:
        baseline_retain = fit_retain_probe(baseline[retain_tune], labels[retain_tune], seed=ctx.seed)
        fresh_retain = fit_retain_probe(unlearned[retain_tune], labels[retain_tune], seed=ctx.seed)
        base_scores = baseline_retain.decision_function(baseline[test_retain])
        new_scores = fresh_retain.decision_function(unlearned[test_retain])
        retain_y = labels[test_retain]
        for k in ctx.config.eval.retrieval_ks:
            _add_sample_row(
                rows,
                f"retain_top{k}_fresh_probe",
                topk_hits(retain_y, base_scores, k, classes=baseline_retain.classes_),
                topk_hits(retain_y, new_scores, k, classes=fresh_retain.classes_),
                lower_is_better=False,
                **common,
            )
        base_predictions = baseline_retain.predict(baseline[test_retain])
        new_predictions = fresh_retain.predict(unlearned[test_retain])
        _add_metric_row(
            rows,
            "retain_macro_f1_fresh_probe",
            int(test_retain.sum()),
            lambda idx: (
                macro_f1(retain_y[idx], base_predictions[idx]),
                macro_f1(retain_y[idx], new_predictions[idx]),
            ),
            lower_is_better=False,
            **common,
        )

        retain_groups = groups[test_retain]
        for group in ("canid", "other"):
            group_mask = retain_groups == group
            if not group_mask.any():
                _add_sample_row(
                    rows,
                    f"retain_top1_accuracy_{group}",
                    None,
                    None,
                    lower_is_better=False,
                    **common,
                )
                continue
            _add_sample_row(
                rows,
                f"retain_top1_accuracy_{group}",
                topk_hits(
                    retain_y[group_mask],
                    base_scores[group_mask],
                    1,
                    classes=baseline_retain.classes_,
                ),
                topk_hits(
                    retain_y[group_mask],
                    new_scores[group_mask],
                    1,
                    classes=fresh_retain.classes_,
                ),
                lower_is_better=False,
                **common,
            )

    ret_base = retrieval_hits(
        baseline[test],
        labels[test],
        baseline[tune],
        labels[tune],
        ks=ctx.config.eval.retrieval_ks,
    )
    ret_new = retrieval_hits(
        unlearned[test],
        labels[test],
        unlearned[tune],
        labels[tune],
        ks=ctx.config.eval.retrieval_ks,
    )
    for k in ctx.config.eval.retrieval_ks:
        _add_sample_row(
            rows,
            f"retrieval_R{k}",
            ret_base[k],
            ret_new[k],
            lower_is_better=False,
            **common,
        )

    for group in GROUP_ORDER:
        query_mask = test & (groups == group)
        gallery_mask = tune & (groups == group)
        if not query_mask.any() or not gallery_mask.any():
            for k in ctx.config.eval.retrieval_ks:
                _add_sample_row(
                    rows,
                    f"retrieval_R{k}_{group}",
                    None,
                    None,
                    lower_is_better=False,
                    **common,
                )
            continue
        group_base = retrieval_hits(
            baseline[query_mask],
            labels[query_mask],
            baseline[gallery_mask],
            labels[gallery_mask],
            ks=ctx.config.eval.retrieval_ks,
        )
        group_new = retrieval_hits(
            unlearned[query_mask],
            labels[query_mask],
            unlearned[gallery_mask],
            labels[gallery_mask],
            ks=ctx.config.eval.retrieval_ks,
        )
        for k in ctx.config.eval.retrieval_ks:
            _add_sample_row(
                rows,
                f"retrieval_R{k}_{group}",
                group_base[k],
                group_new[k],
                lower_is_better=False,
                **common,
            )

    dog_drift = _per_image_cosine_distance(baseline[test_dog], unlearned[test_dog])
    retain_drift = _per_image_cosine_distance(baseline[test_retain], unlearned[test_retain])
    _add_sample_row(rows, "embedding_drift_dog", None, dog_drift, lower_is_better=False, **common)
    _add_sample_row(rows, "embedding_drift_retain", None, retain_drift, lower_is_better=True, **common)
    for group in ("canid", "other"):
        group_mask = test & (groups == group)
        _add_sample_row(
            rows,
            f"embedding_drift_{group}",
            None,
            _per_image_cosine_distance(baseline[group_mask], unlearned[group_mask]),
            lower_is_better=True,
            **common,
        )
    _add_sample_row(
        rows,
        "cosine_drift_dog_check",
        None,
        _per_image_cosine_distance(baseline[test_dog], unlearned[test_dog]),
        lower_is_better=False,
        **common,
    )
    _add_scalar_row(
        rows,
        "effective_rank_test",
        effective_rank(baseline[test]),
        effective_rank(unlearned[test]),
        ci_scope="seed",
        seed=ctx.seed,
        lower_is_better=False,
    )
    return rows
