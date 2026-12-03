"""Regression tests for CLIP hash registry duplicate detection."""

from __future__ import annotations

import random
from itertools import combinations

from clip_unlearning.hashing import (
    MAX_SUPPORTED_HAMMING,
    HashRegistry,
    hamming_distance,
    phash_candidate_keys,
)


def test_candidate_keys_recall_all_hashes_within_max_distance() -> None:
    base = 0x123456789ABCDEF0
    base_keys = set(phash_candidate_keys(base))
    checked = 0

    for distance in range(MAX_SUPPORTED_HAMMING + 1):
        for bits in combinations(range(64), distance):
            candidate = base
            for bit in bits:
                candidate ^= 1 << bit
            assert any(key in base_keys for key in phash_candidate_keys(candidate))
            checked += 1

    assert checked == 679_121


def test_key_collision_at_distance_five_is_not_a_duplicate() -> None:
    base = 0x0123456789ABCDEF
    candidate = base ^ (1 << 0) ^ (1 << 8) ^ (1 << 9) ^ (1 << 10) ^ (1 << 11)

    assert hamming_distance(base, candidate) == 5
    assert set(phash_candidate_keys(base)) & set(phash_candidate_keys(candidate))

    registry = HashRegistry(4)
    registry.register("base", base, "tune")
    assert registry.assigned_split("candidate", candidate) is None


def test_exact_sha256_duplicate_is_still_detected() -> None:
    registry = HashRegistry(4)
    registry.register("same-sha", 0, "tune")

    assert registry.assigned_split("same-sha", 12345) == "duplicate-sha256"


def test_multiple_confirmed_candidates_in_different_splits_reject() -> None:
    registry = HashRegistry(4)
    registry.register("first", 0b1111, "tune")
    registry.register("second", 0b11110000, "test")

    assert registry.assigned_split("query", 0) in {"tune", "test"}


def test_registry_does_not_saturate_after_many_collisions() -> None:
    rng = random.Random(2026)
    registry = HashRegistry(4)
    seen_bits: set[tuple[int, ...]] = set()
    registered_values: list[int] = []

    for index in range(5_000):
        while True:
            bits = tuple(sorted(rng.sample(range(32), 5)))
            if bits not in seen_bits:
                break
        seen_bits.add(bits)
        value = sum(1 << bit for bit in bits)
        assert hamming_distance(value, 0) == 5
        registry.register(f"sha-{index}", value, "retain_train")
        registered_values.append(value)

    assert set(phash_candidate_keys(0)) & set(phash_candidate_keys(registered_values[0]))
    assert registry.assigned_split("unrelated", 0) is None
