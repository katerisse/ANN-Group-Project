"""Embedding-level metrics used by the baseline vs unlearned comparison."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score, roc_curve


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(labels).astype(int)
    if len(np.unique(y)) != 2:
        return float("nan")
    return float(roc_auc_score(y, np.asarray(scores)))


def binary_balanced_accuracy(labels: np.ndarray, scores: np.ndarray, threshold: float = 0.0) -> float:
    y = np.asarray(labels).astype(int)
    if len(np.unique(y)) != 2:
        return float("nan")
    predictions = (np.asarray(scores) >= threshold).astype(int)
    return float(balanced_accuracy_score(y, predictions))


def tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, max_fpr: float = 0.01) -> float:
    """Interpolated TPR at a fixed low false-positive rate."""
    y = np.asarray(labels).astype(int)
    if len(np.unique(y)) != 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y, np.asarray(scores))
    return float(np.interp(max_fpr, fpr, tpr))


def topk_accuracy(
    labels: np.ndarray,
    scores: np.ndarray,
    ks: tuple[int, ...],
    *,
    classes: np.ndarray | None = None,
) -> dict[int, float]:
    """Top-k accuracy from class logits/probabilities with shape (n, n_classes).

    When ``classes`` is provided, score columns are interpreted in that label
    order. This is required for sklearn probes, whose ``decision_function``
    columns follow ``probe.classes_`` rather than the raw class-index space.
    """
    y = np.asarray(labels).astype(int)
    matrix = np.asarray(scores)
    predictions = np.argsort(-matrix, axis=1)
    if classes is not None:
        class_labels = np.asarray(classes).astype(int)
        if class_labels.shape[0] != matrix.shape[1]:
            raise ValueError(
                f"classes length {class_labels.shape[0]} does not match "
                f"score columns {matrix.shape[1]}"
            )
        predictions = class_labels[predictions]
    result: dict[int, float] = {}
    for k in ks:
        hits = np.any(predictions[:, :k] == y[:, None], axis=1)
        result[int(k)] = float(hits.mean())
    return result


def macro_f1(labels: np.ndarray, predictions: np.ndarray) -> float:
    return float(f1_score(np.asarray(labels), np.asarray(predictions), average="macro", zero_division=0))


def knn_binary_accuracy(
    query: np.ndarray,
    query_binary_labels: np.ndarray,
    gallery: np.ndarray,
    gallery_binary_labels: np.ndarray,
    *,
    k: int = 10,
) -> float:
    """Cosine kNN dog-vs-retain accuracy using a separate gallery split."""
    q = np.asarray(query, dtype=np.float64)
    g = np.asarray(gallery, dtype=np.float64)
    if q.shape[1] != g.shape[1]:
        raise ValueError("query/gallery embedding dimensions differ")
    q = q / np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-12, None)
    g = g / np.clip(np.linalg.norm(g, axis=1, keepdims=True), 1e-12, None)
    neighbours = np.argsort(-(q @ g.T), axis=1)[:, : min(k, g.shape[0])]
    vote = np.asarray(gallery_binary_labels, dtype=int)[neighbours].mean(axis=1)
    predictions = (vote >= 0.5).astype(int)
    return float((predictions == np.asarray(query_binary_labels, dtype=int)).mean())


def retrieval_recall(
    query: np.ndarray,
    query_labels: np.ndarray,
    gallery: np.ndarray,
    gallery_labels: np.ndarray,
    *,
    ks: tuple[int, ...] = (1, 5),
) -> dict[int, float]:
    """Same-class retrieval R@k using a separate tune/gallery split."""
    q = np.asarray(query, dtype=np.float64)
    g = np.asarray(gallery, dtype=np.float64)
    q = q / np.clip(np.linalg.norm(q, axis=1, keepdims=True), 1e-12, None)
    g = g / np.clip(np.linalg.norm(g, axis=1, keepdims=True), 1e-12, None)
    order = np.argsort(-(q @ g.T), axis=1)
    labels = np.asarray(query_labels)[:, None]
    gallery_labels = np.asarray(gallery_labels)[order]
    result: dict[int, float] = {}
    max_k = max(ks)
    for k in ks:
        hits = np.any(gallery_labels[:, :k] == labels, axis=1)
        result[int(k)] = float(hits.mean())
    del max_k
    return result


def cosine_drift(baseline: np.ndarray, unlearned: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean 1 - cosine similarity between paired baseline/unlearned embeddings."""
    a = np.asarray(baseline, dtype=np.float64)
    b = np.asarray(unlearned, dtype=np.float64)
    if mask is not None:
        a, b = a[mask], b[mask]
    if len(a) == 0:
        return float("nan")
    a = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)
    b = b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-12, None)
    return float(np.mean(1.0 - np.sum(a * b, axis=1)))


def effective_rank(embeddings: np.ndarray) -> float:
    """Exponential of singular-value entropy; lower means a more collapsed space."""
    matrix = np.asarray(embeddings, dtype=np.float64)
    if matrix.size == 0:
        return float("nan")
    singular = np.linalg.svd(matrix - matrix.mean(axis=0), compute_uv=False)
    probabilities = singular**2 / max(np.sum(singular**2), 1e-12)
    probabilities = probabilities[probabilities > 0]
    entropy = float(-np.sum(probabilities * np.log(probabilities)))
    return float(np.exp(entropy))


def bootstrap_ci(
    values: np.ndarray,
    *,
    n_samples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for a sample-level metric."""
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(n_samples, array.size))
    means = array[indices].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def summarize(
    values: np.ndarray,
    *,
    n_samples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    low, high = bootstrap_ci(array, n_samples=n_samples, alpha=alpha, seed=seed)
    return {
        "mean": float(array.mean()) if array.size else float("nan"),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "ci_low": low,
        "ci_high": high,
        "n": int(array.size),
    }


def paired_delta_summary(
    before: np.ndarray,
    after: np.ndarray,
    *,
    n_samples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float | int]:
    delta = np.asarray(after, dtype=np.float64) - np.asarray(before, dtype=np.float64)
    return summarize(delta, n_samples=n_samples, alpha=alpha, seed=seed)


def zero_shot_dog_metrics(
    image_embeddings: np.ndarray,
    dog_text_embedding: np.ndarray,
    other_text_embedding: np.ndarray,
    *,
    logit_scale: float = 100.0,
) -> dict[str, float]:
    """Mean dog probability and rank for a dog-vs-not-dog prompt pair."""
    image = np.asarray(image_embeddings, dtype=np.float64)
    dog = np.asarray(dog_text_embedding, dtype=np.float64).reshape(-1)
    other = np.asarray(other_text_embedding, dtype=np.float64).reshape(-1)
    dog_logit = (image @ dog) * logit_scale
    other_logit = (image @ other) * logit_scale
    stacked = np.stack([dog_logit, other_logit], axis=1)
    probabilities = np.exp(stacked - stacked.max(axis=1, keepdims=True))
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    rank = 1 + (probabilities[:, 0] < probabilities[:, 1]).astype(int)
    return {
        "dog_probability_mean": float(probabilities[:, 0].mean()),
        "dog_rank_mean": float(rank.mean()),
    }
