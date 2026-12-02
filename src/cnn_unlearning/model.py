"""From-scratch CNN builder for the fixed 100-class subset."""

from __future__ import annotations

import json
from pathlib import Path

import tensorflow as tf

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLASS_INDEX = ROOT / "manifests" / "cnn_unlearning" / "subset_class_index.json"


def load_class_count(class_index_path: str | Path = DEFAULT_CLASS_INDEX) -> int:
    """Return the number of classes in the subset class index."""
    with Path(class_index_path).open() as handle:
        class_index = json.load(handle)
    return len(class_index)


def build_model(
    class_index_path: str | Path = DEFAULT_CLASS_INDEX,
    image_size: int = 64,
) -> tf.keras.Model:
    """Build a small from-scratch CNN with logits sized from the class index."""
    num_classes = load_class_count(class_index_path)
    inputs = tf.keras.Input(shape=(image_size, image_size, 3))
    x = tf.keras.layers.Rescaling(1 / 127.5)(inputs)
    for filters in (32, 64, 128, 256):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    outputs = tf.keras.layers.Dense(num_classes)(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs)
