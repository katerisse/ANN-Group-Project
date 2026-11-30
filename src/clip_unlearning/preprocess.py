"""Thin wrappers around OpenCLIP's own image preprocessing."""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import Compose


def image_to_batch(
    source: str | Path | Image.Image,
    preprocess: Compose,
    *,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Decode RGB and apply the supplied OpenCLIP transform to a 1-image batch."""
    if isinstance(source, Image.Image):
        image = source.convert("RGB")
    else:
        with Image.open(source) as opened:
            image = opened.convert("RGB")
    tensor = preprocess(image).unsqueeze(0)
    if device is not None:
        tensor = tensor.to(device)
    return tensor


def assert_preprocess_parity(
    image: Image.Image,
    pipeline_preprocess: Compose,
    reference_preprocess: Compose,
    *,
    atol: float = 1e-6,
) -> None:
    """Fail if the pipeline transform differs from the reference transform."""
    actual = pipeline_preprocess(image.convert("RGB")).unsqueeze(0)
    expected = reference_preprocess(image.convert("RGB")).unsqueeze(0)
    if not torch.allclose(actual, expected, atol=atol, rtol=0.0):
        raise AssertionError("OpenCLIP preprocessing parity check failed")
