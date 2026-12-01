"""Exact and perceptual hashing helpers for ImageNet manifest auditing."""

from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def phash_keys(value: int, blocks: int = 4, bits_per_block: int = 16) -> list[tuple[int, int]]:
    """Multi-index keys for pHash lookup within Hamming distance <= 4.

    Four 16-bit blocks guarantee that two hashes within distance 4 share at least
    one block differing by at most one bit.
    """
    keys: list[tuple[int, int]] = []
    for block in range(blocks):
        shift = block * bits_per_block
        mask = (1 << bits_per_block) - 1
        base = (value >> shift) & mask
        keys.append((block, base))
        for bit in range(bits_per_block):
            keys.append((block, base ^ (1 << bit)))
    return keys


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class HashRegistry:
    """Tracks exact and near-duplicate hashes already assigned to a split."""

    def __init__(self, max_hamming: int) -> None:
        self.max_hamming = max_hamming
        self.seen_sha256: set[str] = set()
        self.split_by_key: dict[tuple[int, int], set[str]] = {}

    def assigned_split(self, sha256: str, phash: int) -> str | None:
        if sha256 in self.seen_sha256:
            return "duplicate-sha256"
        for key in phash_keys(phash):
            splits = self.split_by_key.get(key)
            if splits:
                return next(iter(splits))
        return None

    def register(self, sha256: str, phash: int, split: str) -> None:
        self.seen_sha256.add(sha256)
        for key in phash_keys(phash):
            self.split_by_key.setdefault(key, set()).add(split)
