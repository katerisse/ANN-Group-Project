"""Tests for the from-scratch CNN builder and resize helper."""

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from cnn_unlearning.data import resize_to_64
from cnn_unlearning.model import build_model
from cnn_unlearning.seeding import set_seed

ROOT = Path(__file__).resolve().parents[2]
CLASS_INDEX = ROOT / "manifests" / "cnn_unlearning" / "subset_class_index.json"


def synthetic_batch(batch_size: int = 2) -> tuple[tf.Tensor, tf.Tensor]:
    images = tf.zeros((batch_size, 224, 224, 3), dtype=tf.float32)
    labels = tf.zeros((batch_size,), dtype=tf.int32)
    return images, labels


def test_model_output_width_matches_class_index() -> None:
    with CLASS_INDEX.open() as handle:
        num_classes = len(json.load(handle))

    model = build_model()

    assert model(tf.zeros((2, 64, 64, 3))).shape == (2, num_classes)


def test_same_seed_gives_identical_initial_weights() -> None:
    set_seed(2026)
    first = build_model()
    set_seed(2026)
    second = build_model()

    for weight_a, weight_b in zip(first.get_weights(), second.get_weights()):
        assert np.max(np.abs(weight_a - weight_b)) == 0.0


def test_resize_to_64_maps_train_and_eval_batches() -> None:
    train_dataset = tf.data.Dataset.from_tensors(synthetic_batch())
    eval_dataset = tf.data.Dataset.from_tensors(synthetic_batch())

    for dataset in (train_dataset, eval_dataset):
        images, labels = next(iter(resize_to_64(dataset)))
        assert images.shape == (2, 64, 64, 3)
        assert labels.shape == (2,)
