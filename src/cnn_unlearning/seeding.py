"""Local deterministic seeding for the CNN unlearning experiment."""

from __future__ import annotations

import keras
import tensorflow as tf

_DETERMINISM_ENABLED = False


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and TensorFlow, then enable deterministic ops.

    ``enable_op_determinism`` makes results reproducible, but can slow GPU
    training, and TensorFlow raises an error if an op has no deterministic GPU
    implementation.
    """
    keras.utils.set_random_seed(seed)

    global _DETERMINISM_ENABLED
    if not _DETERMINISM_ENABLED:
        tf.config.experimental.enable_op_determinism()
        _DETERMINISM_ENABLED = True
