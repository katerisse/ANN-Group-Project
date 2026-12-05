"""Tests for CNN subset evaluation metrics."""

from pathlib import Path

import numpy as np

from scripts.cnn_unlearning.evaluate import compute_metrics, load_subset_metadata

ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = ROOT / "manifests" / "cnn_unlearning" / "subset_class_index.json"


def test_single_dog_prediction_metrics_and_per_class_rows() -> None:
    subset_seed, class_list, class_meta = load_subset_metadata(INDEX_PATH)
    labels = np.repeat(np.arange(100), 25)
    dog_label = next(entry["remapped_label"] for entry in class_meta if entry["group"] == "dog")
    logits = np.zeros((2500, 100), dtype=np.float32)
    logits[:, dog_label] = 1.0

    summary, per_class_rows = compute_metrics(logits, labels, class_meta)

    assert summary["overall_top1"] == 25 / 2500
    assert summary["overall_total"] == 2500
    assert summary["dog_group_top1"] == 25 / 625
    assert summary["dog_group_total"] == 625
    assert summary["retained_non_dog_micro_top1"] == 0.0
    assert summary["retained_total"] == 1875
    assert summary["canid_accuracy"] == 0.0
    assert summary["canid_total"] == 125
    assert subset_seed == 2026
    assert len(class_list) == 100
    assert len(per_class_rows) == 100
    assert sum(row["n_total"] for row in per_class_rows) == 2500
