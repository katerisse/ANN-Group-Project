import numpy as np
import pytest

from clip_unlearning.metrics import (
    binary_balanced_accuracy,
    binary_correctness,
    bootstrap_ci,
    cosine_drift,
    effective_rank,
    knn_binary_accuracy,
    macro_f1,
    paired_bootstrap,
    paired_delta_summary,
    retrieval_hits,
    retrieval_recall,
    roc_auc,
    summarize,
    topk_accuracy,
    topk_hits,
    tpr_at_fpr,
    zero_shot_dog_metrics,
    zero_shot_dog_scores,
)


def test_classification_metrics() -> None:
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.0, 1.0, 2.0, 3.0])
    assert roc_auc(labels, scores) == 1.0
    assert binary_balanced_accuracy(labels, scores, threshold=1.5) == 1.0
    assert tpr_at_fpr(labels, scores, max_fpr=0.5) == pytest.approx(1.0)

    assert topk_accuracy(np.array([0, 1]), np.array([[0.9, 0.1], [0.2, 0.8]]), (1, 2)) == {1: 1.0, 2: 1.0}
    assert macro_f1(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 1])) == 1.0


def test_binary_correctness_matches_thresholded_predictions() -> None:
    labels = np.array([0, 0, 1, 1])
    scores = np.array([-1.0, 0.5, -0.5, 2.0])

    assert binary_correctness(labels, scores).tolist() == [1.0, 0.0, 0.0, 1.0]
    assert binary_correctness(labels, scores, threshold=1.0).tolist() == [1.0, 1.0, 0.0, 1.0]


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


def test_topk_hits_match_topk_accuracy_and_labels() -> None:
    labels = np.array([0, 4])
    scores = np.array([[0.9, 0.2, 0.1], [0.1, 0.8, 0.2]])
    classes = np.array([0, 2, 4])

    hits = topk_hits(labels, scores, 1, classes=classes)
    assert hits.tolist() == [True, False]
    assert topk_accuracy(labels, scores, (1,), classes=classes)[1] == pytest.approx(0.5)


def test_probe_free_metrics() -> None:
    query = np.array([[1.0, 0.0], [-1.0, 0.0]])
    query_labels = np.array([1, 0])
    gallery = np.array([[1.0, 0.0], [-1.0, 0.0]])
    gallery_labels = np.array([1, 0])
    assert knn_binary_accuracy(query, query_labels, gallery, gallery_labels, k=1) == 1.0

    class_labels = np.array([0, 1])
    recall = retrieval_recall(query, class_labels, gallery, class_labels, ks=(1, 5))
    assert recall == {1: 1.0, 5: 1.0}
    hits = retrieval_hits(query, class_labels, gallery, class_labels, ks=(1, 5))
    assert hits[1].tolist() == [True, True]
    assert hits[5].tolist() == [True, True]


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

    arrays = zero_shot_dog_scores(
        np.array([[1.0, 0.0], [0.0, 1.0]]),
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
        logit_scale=1.0,
    )
    assert arrays["dog_probability"].shape == (2,)
    assert arrays["dog_rank"].tolist() == [1.0, 2.0]
    single = zero_shot_dog_scores(
        np.array([[1.0, 0.0]]),
        np.array([1.0, 0.0]),
        np.array([0.0, 1.0]),
        logit_scale=1.0,
    )
    assert single["dog_probability"].mean() == pytest.approx(zs["dog_probability_mean"])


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


def test_small_samples_do_not_fabricate_intervals_or_std() -> None:
    low, high = bootstrap_ci([3.0], n_samples=100, seed=0)
    assert np.isnan(low) and np.isnan(high)

    summary = summarize([3.0], n_samples=100, seed=0)
    assert summary["mean"] == pytest.approx(3.0)
    assert np.isnan(summary["std"])
    assert np.isnan(summary["ci_low"])
    assert np.isnan(summary["ci_high"])
    assert summary["n"] == 1

    delta = paired_delta_summary([1.0], [2.0], n_samples=100, seed=0)
    assert delta["mean"] == pytest.approx(1.0)
    assert np.isnan(delta["std"])
    assert np.isnan(delta["ci_low"])
    assert np.isnan(delta["ci_high"])
    assert delta["n"] == 1


def test_paired_bootstrap_resamples_matching_rows() -> None:
    baseline = np.arange(20, dtype=float)
    unlearned = baseline + 5.0
    summary = paired_bootstrap(baseline, unlearned, n_samples=100, seed=0)

    assert summary["baseline_mean"] == pytest.approx(baseline.mean())
    assert summary["unlearned_mean"] == pytest.approx(unlearned.mean())
    assert summary["delta_mean"] == pytest.approx(5.0)
    assert summary["delta_ci_low"] == pytest.approx(5.0)
    assert summary["delta_ci_high"] == pytest.approx(5.0)
    assert summary["n"] == 20
