"""Shared fixtures. All model fixtures use random weights; no download is required."""

from __future__ import annotations

import pytest

from clip_unlearning.model import load_model


@pytest.fixture(scope="module")
def random_bundle():
    return load_model(model_name="ViT-B-16", pretrained=None, device="cpu")
