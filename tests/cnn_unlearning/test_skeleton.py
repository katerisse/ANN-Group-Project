"""Smoke test for the isolated CNN unlearning skeleton."""

from pathlib import Path

import cnn_unlearning


def test_skeleton_prefixes_exist() -> None:
    root = Path(__file__).resolve().parents[2]
    placeholders = (
        "src/cnn_unlearning/__init__.py",
        "configs/cnn_unlearning/__init__.py",
        "scripts/cnn_unlearning/__init__.py",
        "manifests/cnn_unlearning/__init__.py",
        "tests/cnn_unlearning/.gitkeep",
    )

    assert cnn_unlearning.__name__ == "cnn_unlearning"
    source_package = (root / "src" / "cnn_unlearning").resolve()
    package_path = Path(cnn_unlearning.__file__).resolve()
    assert source_package in package_path.parents
    assert all((root / path).is_file() for path in placeholders)
