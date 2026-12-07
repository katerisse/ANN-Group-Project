import numpy as np
import pytest

from clip_unlearning.metrics import (
    binary_balanced_accuracy,
    bootstrap_ci,
    cosine_drift,
    effective_rank,
    knn_binary_accuracy,
    macro_f1,
    paired_delta_summary,
    retrieval_recall,
    roc_auc,
    summarize,
    topk_accuracy,
    tpr_at_fpr,
    zero_shot_dog_metrics,
)


def test_classification_metrics() -> None:
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.0, 1.0, 2.0, 3.0])
    assert roc_auc(labels, scores) == 1.0
    assert binary_balanced_accuracy(labels, scores, threshold=1.5) == 1.0
    assert tpr_at_fpr(labels, scores, max_fpr=0.5) == pytest.approx(1.0)

    assert topk_accuracy(np.array([0, 1]), np.array([[0.9, 0.1], [0.2, 0.8]]), (1, 2)) == {1: 1.0, 2: 1.0}
    assert macro_f1(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1])) == 1.0


def test_topk_accuracy_maps_scores_through_class_labels() -> None:
    labels = np.array([3])
    scores = np.array([[0.1, 0.2, 0.9]])  # column 2 is class 3
    classes = np.array([0, 1, 3])

    # Raw column positions are not class labels.
    assert topk_accuracy(labels, scores, (1,))[1] == 0.0
    assert topk_accuracy(labels, scores, (1,), classes=classes)[1] == 1.0
    assert topk_accuracy(labels, scores, (2,), classes=classes)[2] == 1.0

    with pytest.raises(ValueError, match="classes length"):
        topk_accuracy(labels, scores, (1,), classes=np.array([0, 1]))


def test_probe_free_metrics() -> None:
    query = np.array([[1.0, 0.0], [-1.0, 0.0]])
    query_labels = np.array([1, 0])
    gallery = np.array([[1.0, 0.0], [-1.0, 0.0]])
    gallery_labels = np.array([1, 0])
    assert knn_binary_accuracy(query, query_labels, gallery, gallery_labels, k=1) == 1.0

    class_labels = np.array([0, 1])
    recall = retrieval_recall(query, class_labels, gallery, class_labels, ks=(1, 5))
    assert recall == {1: 1.0, 5: 1.0}


def test_drift_and_rank_metrics() -> None:
    a = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert cosine_drift(a, a) == pytest.approx(0.0)
    assert cosine_drift(a, a[:, ::-1]) == pytest.approx(1.0)
    assert effective_rank(a) > 0.0

    zs = zero_shot_dog_metrics(
        np.array([[1.0, 0.0]]),
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
        logit_scale=1.0,
    )
    assert zs["dog_probability_mean"] > 0.7
    assert zs["dog_rank_mean"] == 1.0


def test_bootstrap_summaries() -> None:
    values = np.arange(20, dtype=float)
    low, high = bootstrap_ci(values, n_samples=100, seed=0)
    assert low < high
    assert low <= values.mean() <= high

    summary = summarize(values, n_samples=100, seed=0)
    assert summary["mean"] == pytest.approx(values.mean())
    assert summary["n"] == 20
    delta = paired_delta_summary(values, values + 1, n_samples=100, seed=0)
    assert delta["mean"] == pytest.approx(1.0)
