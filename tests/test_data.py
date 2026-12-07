import shutil
from pathlib import Path

import pytest
from PIL import Image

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
from clip_unlearning.hashing import hamming_distance, sha256_file
from clip_unlearning.sampling import image_meta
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


def _copy_with_one_pixel_change(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as source_image:
        image = source_image.convert("RGB")
        red, green, blue = image.getpixel((0, 0))
        image.putpixel((0, 0), ((red + 1) % 256, green, blue))
        image.save(destination, quality=95)


def _make_cross_class_duplicate_dataset(root: Path) -> None:
    for index in range(5):
        make_jpeg(root / "chihuahua" / f"{index:03d}.jpg", seed=900 + index)
    for index in range(4):
        make_jpeg(root / "timber_wolf" / f"{index:03d}.jpg", seed=910 + index)
    for index in range(4):
        make_jpeg(root / "tench" / f"{index:03d}.jpg", seed=920 + index)

    shutil.copyfile(root / "chihuahua" / "000.jpg", root / "timber_wolf" / "dup.jpg")
    _copy_with_one_pixel_change(
        root / "chihuahua" / "001.jpg",
        root / "tench" / "near.jpg",
    )


def test_manifest_rejects_cross_class_duplicates_and_near_duplicates(tmp_path: Path) -> None:
    root = tmp_path / "duplicate_dataset"
    _make_cross_class_duplicate_dataset(root)

    assert sha256_file(root / "chihuahua" / "000.jpg") == sha256_file(
        root / "timber_wolf" / "dup.jpg"
    )
    dog_meta, dog_reason = image_meta(
        root,
        "chihuahua",
        "001.jpg",
        hash_size=8,
        highfreq_factor=4,
    )
    near_meta, near_reason = image_meta(
        root,
        "tench",
        "near.jpg",
        hash_size=8,
        highfreq_factor=4,
    )
    assert dog_reason is None and dog_meta is not None
    assert near_reason is None and near_meta is not None
    assert hamming_distance(dog_meta.phash, near_meta.phash) <= 4

    classes = build_class_index(root, expected_classes=3, validate_ontology=False)
    budget = SamplingBudget(2, 1, 1, 1)
    result = build_manifest(root, classes, seed=42, budget=budget)

    assert result.shortfalls == []
    assert len(result.manifest) == 13
    assert split_counts(result.manifest) == {
        "forget_train": 2,
        "retain_train": 4,
        "relearn": 1,
        "tune": 3,
        "test": 3,
    }
    assert result.manifest["relative_path"].is_unique
    assert result.manifest["sha256"].is_unique

    selected = [
        (str(row.split), int(str(row.phash), 16))
        for row in result.manifest.itertuples(index=False)
    ]
    for index, (split_a, phash_a) in enumerate(selected):
        for split_b, phash_b in selected[index + 1 :]:
            if split_a != split_b:
                assert hamming_distance(phash_a, phash_b) > 4


def test_corrected_registry_manifest_is_deterministic_and_shortfall_still_fails(
    tmp_path: Path,
) -> None:
    classes = _make_classes(tmp_path)
    budget = SamplingBudget(2, 1, 1, 1)
    first = build_manifest(tmp_path, classes, seed=42, budget=budget)
    second = build_manifest(tmp_path, classes, seed=42, budget=budget)

    assert first.shortfalls == []
    assert manifest_sha256(first.manifest) == manifest_sha256(second.manifest)

    small_root = tmp_path / "small"
    small_classes = _make_classes(small_root, images_per_class=3)
    with pytest.raises(ManifestError, match="shortfall"):
        _build_strict(small_root, small_classes, budget)
