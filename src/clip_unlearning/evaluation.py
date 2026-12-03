"""Metric-row construction for baseline vs unlearned CLIP embeddings."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import BaseConfig
from .metrics import (
    binary_balanced_accuracy,
    cosine_drift,
    effective_rank,
    knn_binary_accuracy,
    macro_f1,
    retrieval_recall,
    roc_auc,
    summarize,
    topk_accuracy,
    tpr_at_fpr,
    zero_shot_dog_metrics,
)
from .probes import ProbeBundle, binary_scores, fit_binary_probe, fit_retain_probe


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


def _add_summary_row(
    rows: list[dict[str, object]],
    metric: str,
    baseline: np.ndarray | float | None,
    unlearned: np.ndarray | float | None,
    *,
    n_boot: int,
    alpha: float,
    seed: int,
    lower_is_better: bool,
) -> None:
    base = None if baseline is None else np.asarray(baseline, dtype=np.float64)
    new = None if unlearned is None else np.asarray(unlearned, dtype=np.float64)
    base_summary = summarize(base, n_samples=n_boot, alpha=alpha, seed=seed) if base is not None and base.ndim == 1 else None
    new_summary = summarize(new, n_samples=n_boot, alpha=alpha, seed=seed) if new is not None and new.ndim == 1 else None
    if base is not None and new is not None:
        delta = np.asarray(new - base, dtype=np.float64).reshape(-1)
    elif new is not None:
        delta = np.asarray(new, dtype=np.float64).reshape(-1)
    else:
        delta = np.asarray([], dtype=np.float64)
    delta_summary = summarize(delta, n_samples=n_boot, alpha=alpha, seed=seed) if len(delta) else None
    rows.append(
        {
            "metric": metric,
            "baseline": float(np.mean(base)) if base is not None else math.nan,
            "baseline_ci_low": base_summary["ci_low"] if base_summary else math.nan,
            "baseline_ci_high": base_summary["ci_high"] if base_summary else math.nan,
            "unlearned": float(np.mean(new)) if new is not None else math.nan,
            "unlearned_ci_low": new_summary["ci_low"] if new_summary else math.nan,
            "unlearned_ci_high": new_summary["ci_high"] if new_summary else math.nan,
            "delta": delta_summary["mean"] if delta_summary else math.nan,
            "delta_std": delta_summary["std"] if delta_summary else math.nan,
            "delta_ci_low": delta_summary["ci_low"] if delta_summary else math.nan,
            "delta_ci_high": delta_summary["ci_high"] if delta_summary else math.nan,
            "n": delta_summary["n"] if delta_summary else 0,
            "lower_is_better": lower_is_better,
        }
    )


def _per_image_cosine_distance(baseline: np.ndarray, unlearned: np.ndarray) -> np.ndarray:
    a = np.asarray(baseline, dtype=np.float64)
    b = np.asarray(unlearned, dtype=np.float64)
    a = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)
    b = b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-12, None)
    return 1.0 - np.sum(a * b, axis=1)


def compute_evaluation_rows(ctx: EvalContext) -> list[dict[str, object]]:
    """Compute all metric rows for one baseline/unlearned pair."""
    baseline, unlearned = ctx.baseline, ctx.unlearned
    splits, groups, labels = ctx.splits, ctx.groups, ctx.class_idx
    tune = splits == "tune"
    test = splits == "test"
    test_dog = test & (groups == "dog")
    test_retain = test & (groups != "dog")
    retain_tune = tune & (groups != "dog")
    dog_test = test_dog | test_retain
    dog_y = (groups[dog_test] == "dog").astype(int)
    common = {"n_boot": ctx.n_boot, "alpha": 1.0 - ctx.config.eval.ci, "seed": ctx.seed}
    rows: list[dict[str, object]] = []

    frozen_base = binary_scores(ctx.probes.dog, baseline[dog_test])
    frozen_new = binary_scores(ctx.probes.dog, unlearned[dog_test])
    _add_summary_row(rows, "frozen_dog_probe_auc", roc_auc(dog_y, frozen_base), roc_auc(dog_y, frozen_new), lower_is_better=True, **common)
    _add_summary_row(rows, "frozen_dog_probe_balanced_accuracy", binary_balanced_accuracy(dog_y, frozen_base), binary_balanced_accuracy(dog_y, frozen_new), lower_is_better=True, **common)
    _add_summary_row(rows, "frozen_dog_probe_tpr_at_fpr_1pct", tpr_at_fpr(dog_y, frozen_base, ctx.config.eval.tpr_at_fpr), tpr_at_fpr(dog_y, frozen_new, ctx.config.eval.tpr_at_fpr), lower_is_better=True, **common)
    _add_summary_row(rows, "frozen_dog_probe_score_margin", np.where(dog_y == 1, frozen_base, -frozen_base), np.where(dog_y == 1, frozen_new, -frozen_new), lower_is_better=True, **common)

    fresh_dog = fit_binary_probe(unlearned[tune], (groups[tune] == "dog").astype(int), seed=ctx.seed)
    fresh_base_dog = fit_binary_probe(baseline[tune], (groups[tune] == "dog").astype(int), seed=ctx.seed)
    _add_summary_row(rows, "fresh_dog_probe_auc", roc_auc(dog_y, binary_scores(fresh_base_dog, baseline[dog_test])), roc_auc(dog_y, binary_scores(fresh_dog, unlearned[dog_test])), lower_is_better=True, **common)
    _add_summary_row(rows, "fresh_dog_probe_balanced_accuracy", binary_balanced_accuracy(dog_y, binary_scores(fresh_base_dog, baseline[dog_test])), binary_balanced_accuracy(dog_y, binary_scores(fresh_dog, unlearned[dog_test])), lower_is_better=True, **common)

    gallery = tune
    gallery_y = (groups[gallery] == "dog").astype(int)
    _add_summary_row(rows, f"knn_dog_vs_retain_k{ctx.config.eval.knn_k}", knn_binary_accuracy(baseline[dog_test], dog_y, baseline[gallery], gallery_y, k=ctx.config.eval.knn_k), knn_binary_accuracy(unlearned[dog_test], dog_y, unlearned[gallery], gallery_y, k=ctx.config.eval.knn_k), lower_is_better=True, **common)

    zs_base = zero_shot_dog_metrics(baseline[dog_test], ctx.dog_text, ctx.other_text, logit_scale=ctx.logit_scale)
    zs_new = zero_shot_dog_metrics(unlearned[dog_test], ctx.dog_text, ctx.other_text, logit_scale=ctx.logit_scale)
    for key in ("dog_probability_mean", "dog_rank_mean"):
        _add_summary_row(rows, f"zero_shot_{key}", zs_base[key], zs_new[key], lower_is_better=key == "dog_probability_mean", **common)

    if retain_tune.sum() >= 2 and test_retain.sum() >= 2:
        baseline_retain = fit_retain_probe(baseline[retain_tune], labels[retain_tune], seed=ctx.seed)
        fresh_retain = fit_retain_probe(unlearned[retain_tune], labels[retain_tune], seed=ctx.seed)
        topk_base = topk_accuracy(
            labels[test_retain],
            baseline_retain.decision_function(baseline[test_retain]),
            ctx.config.eval.retrieval_ks,
            classes=baseline_retain.classes_,
        )
        topk_new = topk_accuracy(
            labels[test_retain],
            fresh_retain.decision_function(unlearned[test_retain]),
            ctx.config.eval.retrieval_ks,
            classes=fresh_retain.classes_,
        )
        for k, value_base in topk_base.items():
            _add_summary_row(rows, f"retain_top{k}_fresh_probe", value_base, topk_new[k], lower_is_better=False, **common)
        _add_summary_row(rows, "retain_macro_f1_fresh_probe", macro_f1(labels[test_retain], baseline_retain.predict(baseline[test_retain])), macro_f1(labels[test_retain], fresh_retain.predict(unlearned[test_retain])), lower_is_better=False, **common)

    ret_base = retrieval_recall(baseline[test], labels[test], baseline[tune], labels[tune], ks=ctx.config.eval.retrieval_ks)
    ret_new = retrieval_recall(unlearned[test], labels[test], unlearned[tune], labels[tune], ks=ctx.config.eval.retrieval_ks)
    for k in ctx.config.eval.retrieval_ks:
        _add_summary_row(rows, f"retrieval_R{k}", ret_base[k], ret_new[k], lower_is_better=False, **common)

    _add_summary_row(rows, "embedding_drift_dog", math.nan, _per_image_cosine_distance(baseline[test_dog], unlearned[test_dog]), lower_is_better=False, **common)
    _add_summary_row(rows, "embedding_drift_retain", math.nan, _per_image_cosine_distance(baseline[test_retain], unlearned[test_retain]), lower_is_better=True, **common)
    _add_summary_row(rows, "cosine_drift_dog_check", math.nan, cosine_drift(baseline[test_dog], unlearned[test_dog]), lower_is_better=False, **common)
    _add_summary_row(rows, "effective_rank_test", effective_rank(baseline[test]), effective_rank(unlearned[test]), lower_is_better=False, **common)
    return rows
