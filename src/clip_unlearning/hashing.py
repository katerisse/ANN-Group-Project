"""Exact and perceptual hashing helpers for ImageNet manifest auditing."""

from __future__ import annotations

import hashlib
from itertools import combinations
from pathlib import Path

MAX_SUPPORTED_HAMMING = 4
_PHASH_CANDIDATE_BLOCKS = 8
_PHASH_CANDIDATE_BITS_PER_BLOCK = 8
_PHASH_CANDIDATE_BLOCK_COMBINATIONS = tuple(
    combinations(range(_PHASH_CANDIDATE_BLOCKS), 4)
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def phash_keys(value: int, blocks: int = 4, bits_per_block: int = 16) -> list[tuple[int, int]]:
    """Multi-index keys for pHash lookup within Hamming distance <= 4.

    Four 16-bit blocks guarantee that two hashes within distance 4 share at least
    one block differing by at most one bit. A key hit identifies a candidate only;
    callers must verify the full Hamming distance before rejecting an image.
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


def phash_candidate_keys(value: int) -> list[int]:
    """Return complete four-block candidate keys for a 64-bit pHash.

    Eight 8-bit blocks guarantee that two hashes within Hamming distance 4 share
    at least four identical blocks. Indexing every four-block combination therefore
    finds every true candidate. A shared key is still only a candidate signal; the
    caller must verify the full Hamming distance.
    """
    blocks = [
        (value >> (_PHASH_CANDIDATE_BITS_PER_BLOCK * block)) & 0xFF
        for block in range(_PHASH_CANDIDATE_BLOCKS)
    ]
    return [
        (blocks[a] << 24) | (blocks[b] << 16) | (blocks[c] << 8) | blocks[d]
        for a, b, c, d in _PHASH_CANDIDATE_BLOCK_COMBINATIONS
    ]


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class HashRegistry:
    """Tracks exact and near-duplicate hashes already assigned to a split."""

    def __init__(self, max_hamming: int) -> None:
        if not 0 <= max_hamming <= MAX_SUPPORTED_HAMMING:
            raise ValueError(
                f"HashRegistry requires max_hamming between 0 and {MAX_SUPPORTED_HAMMING}; "
                f"got {max_hamming}"
            )
        self.max_hamming = max_hamming
        self.seen_sha256: set[str] = set()
        self.candidates_by_key: dict[int, list[tuple[int, str]]] = {}

    def assigned_split(self, sha256: str, phash: int) -> str | None:
        if sha256 in self.seen_sha256:
            return "duplicate-sha256"
        for key in phash_candidate_keys(phash):
            for candidate_phash, split in self.candidates_by_key.get(key, ()):
                if hamming_distance(phash, candidate_phash) <= self.max_hamming:
                    return split
        return None

    def register(self, sha256: str, phash: int, split: str) -> None:
        self.seen_sha256.add(sha256)
        for key in phash_candidate_keys(phash):
            self.candidates_by_key.setdefault(key, []).append((phash, split))
