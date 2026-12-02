"""Dataset helpers for the CNN unlearning experiment."""

from __future__ import annotations

import tensorflow as tf


def resize_to_64(dataset: tf.data.Dataset) -> tf.data.Dataset:
    """Resize preprocessed image batches to 64x64, preserving labels."""

    def resize_batch(images: tf.Tensor, labels: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        resized = tf.image.resize(images, [64, 64])
        return resized, labels

    return dataset.map(resize_batch)
