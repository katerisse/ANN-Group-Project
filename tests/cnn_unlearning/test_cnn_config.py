"""Tests for the base CNN unlearning config."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "cnn_unlearning" / "base.json"


def test_base_config_exposes_required_fields() -> None:
    with CONFIG.open() as handle:
        config = json.load(handle)

    assert config == {
        "seed": 2026,
        "image_size": 64,
        "optimizer": "adam",
        "learning_rate": 0.001,
        "batch_size": 32,
        "step_budget": 8000,
    }
