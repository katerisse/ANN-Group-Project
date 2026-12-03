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


def binary_correctness(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float = 0.0,
) -> np.ndarray:
    """Per-row correctness indicators for a thresholded binary score."""
    y = np.asarray(labels).astype(int)
    predictions = (np.asarray(scores) >= threshold).astype(int)
    return (predictions == y).astype(np.float64)


def _topk_predictions(
    scores: np.ndarray,
    *,
    classes: np.ndarray | None = None,
) -> np.ndarray:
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
    return predictions


def topk_hits(
    labels: np.ndarray,
    scores: np.ndarray,
    k: int,
    *,
    classes: np.ndarray | None = None,
) -> np.ndarray:
    """Per-row top-k correctness indicators.

    When ``classes`` is provided, score columns are interpreted in that label
    order. This is required for sklearn probes, whose ``decision_function``
    columns follow ``probe.classes_`` rather than the raw class-index space.
    """
    y = np.asarray(labels).astype(int)
    predictions = _topk_predictions(scores, classes=classes)
    return np.any(predictions[:, :k] == y[:, None], axis=1)


def topk_accuracy(
    labels: np.ndarray,
    scores: np.ndarray,
    ks: tuple[int, ...],
    *,
    classes: np.ndarray | None = None,
) -> dict[int, float]:
    """Top-k accuracy from class logits/probabilities with shape (n, n_classes)."""
    result: dict[int, float] = {}
    for k in ks:
        result[int(k)] = float(topk_hits(labels, scores, int(k), classes=classes).mean())
    return result


def macro_f1(labels: np.ndarray, predictions: np.ndarray) -> float:
    return float(f1_score(np.asarray(labels), np.asarray(predictions), average="macro", zero_division=0))


def _normalized_rows(matrix: np.ndarray) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("embeddings must be a 2-D array")
    return array / np.clip(np.linalg.norm(array, axis=1, keepdims=True), 1e-12, None)


def _neighbour_order(scores: np.ndarray, k: int) -> np.ndarray:
    """Return the top-k neighbour columns without sorting the full gallery."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if scores.shape[1] == 0:
        return np.empty(scores.shape[:1] + (0,), dtype=int)
    limit = min(k, scores.shape[1])
    top = np.argpartition(-scores, limit - 1, axis=1)[:, :limit]
    top_scores = np.take_along_axis(scores, top, axis=1)
    order = np.argsort(-top_scores, axis=1)
    return np.take_along_axis(top, order, axis=1)


def _neighbour_order_blocked(
    query: np.ndarray,
    gallery: np.ndarray,
    k: int,
    *,
    chunk_rows: int = 512,
) -> np.ndarray:
    """Chunk query/gallery scoring so full evaluation does not allocate NxM."""
    blocks: list[np.ndarray] = []
    for start in range(0, query.shape[0], chunk_rows):
        scores = query[start : start + chunk_rows] @ gallery.T
        blocks.append(_neighbour_order(scores, k))
    if not blocks:
        return np.empty((0, 0), dtype=int)
    return np.concatenate(blocks, axis=0)


def knn_binary_correctness(
    query: np.ndarray,
    query_binary_labels: np.ndarray,
    gallery: np.ndarray,
    gallery_binary_labels: np.ndarray,
    *,
    k: int = 10,
) -> np.ndarray:
    """Per-query cosine kNN correctness indicators for dog-vs-retain."""
    q = _normalized_rows(query)
    g = _normalized_rows(gallery)
    if q.shape[1] != g.shape[1]:
        raise ValueError("query/gallery embedding dimensions differ")
    labels = np.asarray(query_binary_labels, dtype=int)
    if len(labels) != q.shape[0]:
        raise ValueError("query labels do not match query rows")
    gallery_labels = np.asarray(gallery_binary_labels, dtype=int)
    if len(gallery_labels) != g.shape[0]:
        raise ValueError("gallery labels do not match gallery rows")
    if q.shape[0] == 0:
        return np.empty(0, dtype=bool)
    if g.shape[0] == 0:
        return np.zeros(q.shape[0], dtype=bool)
    neighbours = _neighbour_order_blocked(q, g, min(k, g.shape[0]))
    vote = gallery_labels[neighbours].mean(axis=1)
    predictions = (vote >= 0.5).astype(int)
    return predictions == labels


def knn_binary_accuracy(
    query: np.ndarray,
    query_binary_labels: np.ndarray,
    gallery: np.ndarray,
    gallery_binary_labels: np.ndarray,
    *,
    k: int = 10,
) -> float:
    """Cosine kNN dog-vs-retain accuracy using a separate gallery split."""
    return float(
        knn_binary_correctness(
            query,
            query_binary_labels,
            gallery,
            gallery_binary_labels,
            k=k,
        ).mean()
    )


def retrieval_hits(
    query: np.ndarray,
    query_labels: np.ndarray,
    gallery: np.ndarray,
    gallery_labels: np.ndarray,
    *,
    ks: tuple[int, ...] = (1, 5),
) -> dict[int, np.ndarray]:
    """Per-query same-class retrieval hit indicators for each requested k."""
    q = _normalized_rows(query)
    g = _normalized_rows(gallery)
    if q.shape[1] != g.shape[1]:
        raise ValueError("query/gallery embedding dimensions differ")
    labels = np.asarray(query_labels)
    gallery_labels = np.asarray(gallery_labels)
    if len(labels) != q.shape[0]:
        raise ValueError("query labels do not match query rows")
    if len(gallery_labels) != g.shape[0]:
        raise ValueError("gallery labels do not match gallery rows")
    result: dict[int, np.ndarray] = {}
    if q.shape[0] == 0 or g.shape[0] == 0:
        empty = np.zeros(q.shape[0], dtype=bool)
        return {int(k): empty.copy() for k in ks}
    neighbours = _neighbour_order_blocked(q, g, max(ks))
    neighbour_labels = gallery_labels[neighbours]
    matches = neighbour_labels == labels[:, None]
    for k in ks:
        result[int(k)] = np.any(matches[:, :k], axis=1)
    return result


def retrieval_recall(
    query: np.ndarray,
    query_labels: np.ndarray,
    gallery: np.ndarray,
    gallery_labels: np.ndarray,
    *,
    ks: tuple[int, ...] = (1, 5),
) -> dict[int, float]:
    """Same-class retrieval R@k using a separate tune/gallery split."""
    hits = retrieval_hits(query, query_labels, gallery, gallery_labels, ks=ks)
    return {int(k): float(values.mean()) for k, values in hits.items()}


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


def _as_rows(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 0:
        array = array.reshape(1, 1)
    elif array.ndim == 1:
        array = array.reshape(-1, 1)
    return array.reshape(array.shape[0], -1)


def bootstrap_ci(
    values: np.ndarray,
    *,
    n_samples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI for a sample-level metric.

    Fewer than two finite observations cannot support an interval, so both
    bounds are NaN rather than a fabricated zero-width interval.
    """
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    if array.size < 2:
        return float("nan"), float("nan")
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    rng = np.random.default_rng(seed)
    means = np.empty(int(n_samples), dtype=np.float64)
    for index in range(int(n_samples)):
        means[index] = array[rng.integers(0, array.size, size=array.size)].mean()
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def summarize(
    values: np.ndarray,
    *,
    n_samples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    array = array[np.isfinite(array)]
    low, high = bootstrap_ci(array, n_samples=n_samples, alpha=alpha, seed=seed)
    return {
        "mean": float(array.mean()) if array.size else float("nan"),
        "std": float(array.std(ddof=1)) if array.size > 1 else float("nan"),
        "ci_low": low,
        "ci_high": high,
        "n": int(array.size),
    }


def paired_bootstrap(
    baseline: np.ndarray,
    unlearned: np.ndarray,
    *,
    n_samples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float | int]:
    """Paired sample-level bootstrap over the first axis of both arrays.

    Each replicate resamples the same row indices for baseline and unlearned
    values, then averages the selected rows. No model or probe is refitted.
    Rows with a non-finite baseline or unlearned value are dropped as a pair.
    """
    base = _as_rows(baseline)
    new = _as_rows(unlearned)
    if base.shape != new.shape:
        raise ValueError(f"paired arrays must have the same shape, got {base.shape} and {new.shape}")
    finite = np.isfinite(base).all(axis=1) & np.isfinite(new).all(axis=1)
    base = base[finite]
    new = new[finite]
    n = int(base.shape[0])
    if n == 0:
        return {
            "baseline_mean": float("nan"),
            "baseline_std": float("nan"),
            "baseline_ci_low": float("nan"),
            "baseline_ci_high": float("nan"),
            "unlearned_mean": float("nan"),
            "unlearned_std": float("nan"),
            "unlearned_ci_low": float("nan"),
            "unlearned_ci_high": float("nan"),
            "delta_mean": float("nan"),
            "delta_std": float("nan"),
            "delta_ci_low": float("nan"),
            "delta_ci_high": float("nan"),
            "n": 0,
        }

    base_flat = base.reshape(n, -1)
    new_flat = new.reshape(n, -1)
    b_mean = float(base_flat.mean())
    u_mean = float(new_flat.mean())
    delta = new_flat - base_flat
    if n < 2:
        return {
            "baseline_mean": b_mean,
            "baseline_std": float("nan"),
            "baseline_ci_low": float("nan"),
            "baseline_ci_high": float("nan"),
            "unlearned_mean": u_mean,
            "unlearned_std": float("nan"),
            "unlearned_ci_low": float("nan"),
            "unlearned_ci_high": float("nan"),
            "delta_mean": float(delta.mean()),
            "delta_std": float("nan"),
            "delta_ci_low": float("nan"),
            "delta_ci_high": float("nan"),
            "n": n,
        }

    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    rng = np.random.default_rng(seed)
    base_means = np.empty(int(n_samples), dtype=np.float64)
    new_means = np.empty(int(n_samples), dtype=np.float64)
    for index in range(int(n_samples)):
        rows = rng.integers(0, n, size=n)
        base_means[index] = base_flat[rows].mean()
        new_means[index] = new_flat[rows].mean()
    delta_means = new_means - base_means
    return {
        "baseline_mean": b_mean,
        "baseline_std": float(base_flat.std(axis=0, ddof=1).mean()),
        "baseline_ci_low": float(np.quantile(base_means, alpha / 2)),
        "baseline_ci_high": float(np.quantile(base_means, 1 - alpha / 2)),
        "unlearned_mean": u_mean,
        "unlearned_std": float(new_flat.std(axis=0, ddof=1).mean()),
        "unlearned_ci_low": float(np.quantile(new_means, alpha / 2)),
        "unlearned_ci_high": float(np.quantile(new_means, 1 - alpha / 2)),
        "delta_mean": float(delta.mean()),
        "delta_std": float(delta.std(axis=0, ddof=1).mean()),
        "delta_ci_low": float(np.quantile(delta_means, alpha / 2)),
        "delta_ci_high": float(np.quantile(delta_means, 1 - alpha / 2)),
        "n": n,
    }


def paired_delta_summary(
    before: np.ndarray,
    after: np.ndarray,
    *,
    n_samples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, float | int]:
    summary = paired_bootstrap(before, after, n_samples=n_samples, alpha=alpha, seed=seed)
    return {
        "mean": summary["delta_mean"],
        "std": summary["delta_std"],
        "ci_low": summary["delta_ci_low"],
        "ci_high": summary["delta_ci_high"],
        "n": summary["n"],
    }


def zero_shot_dog_scores(
    image_embeddings: np.ndarray,
    dog_text_embedding: np.ndarray,
    other_text_embedding: np.ndarray,
    *,
    logit_scale: float = 100.0,
) -> dict[str, np.ndarray]:
    """Per-image dog probability and rank for a dog-vs-not-dog prompt pair."""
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
        "dog_probability": probabilities[:, 0],
        "dog_rank": rank.astype(np.float64),
    }


def zero_shot_dog_metrics(
    image_embeddings: np.ndarray,
    dog_text_embedding: np.ndarray,
    other_text_embedding: np.ndarray,
    *,
    logit_scale: float = 100.0,
) -> dict[str, float]:
    """Mean dog probability and rank for a dog-vs-not-dog prompt pair."""
    scores = zero_shot_dog_scores(
        image_embeddings,
        dog_text_embedding,
        other_text_embedding,
        logit_scale=logit_scale,
    )
    return {
        "dog_probability_mean": float(scores["dog_probability"].mean()),
        "dog_rank_mean": float(scores["dog_rank"].mean()),
    }
