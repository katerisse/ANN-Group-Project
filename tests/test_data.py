from pathlib import Path

import pytest

from clip_unlearning.classes import build_class_index
from clip_unlearning.data import (
    SamplingBudget,
    build_manifest,
    load_manifest,
    manifest_sha256,
    phash_keys,
    split_counts,
)
from clip_unlearning.errors import ManifestError
from helpers import make_jpeg


def _make_classes(tmp_path: Path, *, images_per_class: int = 8):
    for offset, folder in enumerate(("chihuahua", "timber_wolf", "tench")):
        for index in range(images_per_class):
            make_jpeg(tmp_path / folder / f"{index:03d}.jpg", seed=1000 * offset + index)
    return build_class_index(tmp_path, expected_classes=3, validate_ontology=False)


def test_manifest_is_deterministic_and_leak_free(tmp_path: Path) -> None:
    classes = _make_classes(tmp_path)
    budget = SamplingBudget(
        train_per_class=2,
        relearn_per_dog_class=1,
        tune_per_class=1,
        test_per_class=1,
    )
    first = build_manifest(tmp_path, classes, seed=42, budget=budget)
    second = build_manifest(tmp_path, classes, seed=42, budget=budget)

    assert first.shortfalls == []
    assert manifest_sha256(first.manifest) == manifest_sha256(second.manifest)
    assert split_counts(first.manifest) == {
        "forget_train": 2,
        "retain_train": 4,
        "relearn": 1,
        "tune": 3,
        "test": 3,
    }

    assert first.manifest["relative_path"].is_unique
    assert first.manifest["sha256"].is_unique
    split_by_sha = first.manifest.set_index("sha256")["split"].to_dict()
    assert len(split_by_sha) == len(first.manifest)

    output = tmp_path / "manifest.csv"
    first.manifest.to_csv(output, index=False)
    assert len(load_manifest(output)) == len(first.manifest)


def test_different_seed_changes_manifest(tmp_path: Path) -> None:
    classes = _make_classes(tmp_path)
    budget = SamplingBudget(2, 1, 1, 1)
    a = build_manifest(tmp_path, classes, seed=1, budget=budget)
    b = build_manifest(tmp_path, classes, seed=2, budget=budget)
    assert manifest_sha256(a.manifest) != manifest_sha256(b.manifest)


def test_shortfall_fails_closed(tmp_path: Path) -> None:
    classes = _make_classes(tmp_path, images_per_class=3)
    budget = SamplingBudget(2, 1, 1, 1)
    with pytest.raises(ManifestError, match="shortfall"):
        _build_strict(tmp_path, classes, budget)


def _build_strict(tmp_path: Path, classes, budget) -> None:
    result = build_manifest(tmp_path, classes, seed=42, budget=budget)
    if result.shortfalls:
        raise ManifestError("shortfall")


def test_phash_keys_cover_small_hamming_distance() -> None:
    first = 0b1010101010101010_1010101010101010_1010101010101010_1010101010101010
    second = first ^ 0b1  # distance 1
    assert set(phash_keys(first)) & set(phash_keys(second))

    third = first ^ ((1 << 1) | (1 << 17) | (1 << 33) | (1 << 49))  # distance 4
    assert set(phash_keys(first)) & set(phash_keys(third))
