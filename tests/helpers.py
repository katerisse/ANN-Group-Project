"""Small helpers for tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def make_jpeg(path: Path, *, seed: int, size: tuple[int, int] = (32, 32)) -> None:
    """Create a deterministic, visually distinct JPEG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    array = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(array, mode="RGB").save(path, quality=95)
