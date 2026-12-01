"""Per-image metadata and near-duplicate clustering for manifest sampling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import imagehash
from PIL import Image, ImageFile

from .classes import ClassInfo
from .hashing import hamming_distance, sha256_file

ImageFile.LOAD_TRUNCATED_IMAGES = False


@dataclass(frozen=True)
class SamplingBudget:
    train_per_class: int
    relearn_per_dog_class: int
    tune_per_class: int
    test_per_class: int

    def plan(self, group: str) -> list[tuple[str, int]]:
        if group == "dog":
            return [
                ("forget_train", self.train_per_class),
                ("relearn", self.relearn_per_dog_class),
                ("tune", self.tune_per_class),
                ("test", self.test_per_class),
            ]
        return [
            ("retain_train", self.train_per_class),
            ("tune", self.tune_per_class),
            ("test", self.test_per_class),
        ]


@dataclass(frozen=True)
class ImageMeta:
    relative_path: str
    sha256: str
    phash: int
    width: int
    height: int

    def as_row(self, info: ClassInfo, split: str) -> dict[str, object]:
        return {
            "relative_path": self.relative_path,
            "class_idx": info.class_idx,
            "folder": info.folder,
            "group": info.group,
            "is_retain": info.is_retain,
            "split": split,
            "source": "local_imagenet",
            "sha256": self.sha256,
            "phash": f"{self.phash:016x}",
            "width": self.width,
            "height": self.height,
            "status": "ok",
        }


@dataclass
class Cluster:
    items: list[ImageMeta]

    @property
    def representative(self) -> ImageMeta:
        return min(self.items, key=lambda item: item.relative_path)


def image_meta(
    root: Path,
    folder: str,
    filename: str,
    *,
    hash_size: int,
    highfreq_factor: int,
) -> tuple[ImageMeta | None, str | None]:
    """Decode, hash, and measure one JPG. Returns (metadata, failure reason)."""
    path = root / folder / filename
    if path.stat().st_size == 0:
        return None, "zero-byte"

    sha = sha256_file(path)
    try:
        with Image.open(path) as probe:
            probe.verify()
        with Image.open(path) as image:
            image = image.convert("RGB")
            width, height = image.size
            phash = int(
                str(imagehash.phash(image, hash_size=hash_size, highfreq_factor=highfreq_factor)),
                16,
            )
    except Exception as exc:  # noqa: BLE001 - corrupt images are data errors, not crashes
        return None, f"decode-failed: {type(exc).__name__}: {exc}"

    if width <= 0 or height <= 0:
        return None, "invalid-dimensions"

    return ImageMeta(f"{folder}/{filename}", sha, phash, width, height), None


def cluster_near_duplicates(items: list[ImageMeta], max_hamming: int) -> list[Cluster]:
    clusters: list[Cluster] = []
    for item in items:
        for cluster in clusters:
            if any(hamming_distance(item.phash, other.phash) <= max_hamming for other in cluster.items):
                cluster.items.append(item)
                break
        else:
            clusters.append(Cluster([item]))
    return clusters
