"""Deterministic ImageNet manifest construction with hash-aware split assignment."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from .classes import ClassInfo
from .errors import ManifestError
from .hashing import HashRegistry, phash_keys, sha256_file  # noqa: F401 - re-exported
from .sampling import SamplingBudget, cluster_near_duplicates, image_meta

MANIFEST_COLUMNS = [
    "relative_path",
    "class_idx",
    "folder",
    "group",
    "is_retain",
    "split",
    "source",
    "sha256",
    "phash",
    "width",
    "height",
    "status",
]

SPLIT_ORDER = ["forget_train", "retain_train", "relearn", "tune", "test"]


@dataclass
class ManifestBuildResult:
    manifest: pd.DataFrame
    shortfalls: list[dict[str, object]]
    skipped: list[dict[str, str]]

    @property
    def warning_count(self) -> int:
        return len(self.shortfalls) + len(self.skipped)


def _desired_counts(plan: list[tuple[str, int]]) -> dict[str, int]:
    return dict(plan)


def build_manifest(
    root: str | Path,
    classes: Iterable[ClassInfo],
    *,
    seed: int,
    budget: SamplingBudget,
    image_extensions: tuple[str, ...] = (".jpg", ".jpeg"),
    hash_size: int = 8,
    highfreq_factor: int = 4,
    max_hamming: int = 4,
) -> ManifestBuildResult:
    """Build a leak-free manifest from local class folders.

    Sampling is seeded and deterministic. Exact SHA-256 and pHash near-duplicates
    are assigned to at most one split.
    """
    root = Path(root).expanduser()
    if not root.is_dir():
        raise ManifestError(f"ImageNet root does not exist: {root}")

    registry = HashRegistry(max_hamming)
    rows: list[dict[str, object]] = []
    shortfalls: list[dict[str, object]] = []
    skipped: list[dict[str, str]] = []

    for info in classes:
        class_dir = root / info.folder
        if not class_dir.is_dir():
            skipped.append({"relative_path": info.folder, "reason": "missing-class-dir"})
            for split, count in _desired_counts(budget.plan(info.group)).items():
                shortfalls.append({"folder": info.folder, "split": split, "missing": count})
            continue

        filenames = sorted(
            path.name
            for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in image_extensions
        )
        metas = []
        seen_sha_in_class: set[str] = set()
        for filename in filenames:
            meta, reason = image_meta(
                root,
                info.folder,
                filename,
                hash_size=hash_size,
                highfreq_factor=highfreq_factor,
            )
            if reason is not None:
                skipped.append({"relative_path": f"{info.folder}/{filename}", "reason": reason})
                continue
            assert meta is not None
            if meta.sha256 in seen_sha_in_class:
                skipped.append({"relative_path": meta.relative_path, "reason": "duplicate-sha256-in-class"})
                continue
            seen_sha_in_class.add(meta.sha256)
            metas.append(meta)

        representatives = [cluster.representative for cluster in cluster_near_duplicates(metas, max_hamming)]
        rng = random.Random(f"{seed}:{info.folder}")
        rng.shuffle(representatives)

        cursor = 0
        for split, wanted in budget.plan(info.group):
            selected = 0
            while selected < wanted and cursor < len(representatives):
                meta = representatives[cursor]
                cursor += 1
                assigned = registry.assigned_split(meta.sha256, meta.phash)
                if assigned is not None:
                    skipped.append({"relative_path": meta.relative_path, "reason": f"hash-assigned-to-{assigned}"})
                    continue
                registry.register(meta.sha256, meta.phash, split)
                rows.append(meta.as_row(info, split))
                selected += 1
            if selected < wanted:
                shortfalls.append({"folder": info.folder, "split": split, "missing": wanted - selected})

    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    manifest["class_idx"] = manifest["class_idx"].astype(int)
    if not manifest.empty:
        manifest["split"] = pd.Categorical(manifest["split"], categories=SPLIT_ORDER, ordered=True)
        manifest = manifest.sort_values(["split", "class_idx", "relative_path"], kind="stable").reset_index(drop=True)
        manifest["split"] = manifest["split"].astype(str)
    return ManifestBuildResult(manifest=manifest, shortfalls=shortfalls, skipped=skipped)


def manifest_sha256(manifest: pd.DataFrame) -> str:
    payload = manifest.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_manifest(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    missing = [column for column in MANIFEST_COLUMNS if column not in frame.columns]
    if missing:
        raise ManifestError(f"Manifest {path} is missing columns: {missing}")
    return frame


def split_counts(manifest: pd.DataFrame) -> dict[str, int]:
    counts = {split: 0 for split in SPLIT_ORDER}
    for split, count in manifest["split"].value_counts().items():
        counts[str(split)] = int(count)
    return counts
