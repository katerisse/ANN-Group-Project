"""Regression tests for evaluation provenance and resource checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from clip_unlearning.data import manifest_sha256
from clip_unlearning.errors import EvaluationError
from clip_unlearning.provenance import (
    git_sha,
    load_embeddings_sidecar,
    package_versions,
    peak_memory_bytes,
    validate_checkpoint_provenance,
    validate_embedding_provenance,
)


def _fixture(tmp_path: Path) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, object], Path, Path]:
    manifest = pd.DataFrame(
        {
            "relative_path": ["dog/a.jpg", "other/b.jpg"],
            "class_idx": [1, 2],
            "group": ["dog", "other"],
            "split": ["test", "tune"],
        }
    )
    arrays = {
        "pooled": np.zeros((2, 3), dtype=np.float32),
        "projected": np.zeros((2, 4), dtype=np.float32),
        "relative_path": np.array(["dog/a.jpg", "other/b.jpg"]),
        "class_idx": np.array([1, 2], dtype=np.int64),
        "group": np.array(["dog", "other"]),
        "split": np.array(["test", "tune"]),
    }
    sidecar = {
        "num_rows": 2,
        "pooled_shape": [2, 3],
        "projected_shape": [2, 4],
        "manifest_sha256": manifest_sha256(manifest),
    }
    manifest_path = tmp_path / "manifest.csv"
    embeddings_path = tmp_path / "embeddings.npz"
    manifest_path.write_text("placeholder\n")
    embeddings_path.write_bytes(b"placeholder")
    return manifest, arrays, sidecar, embeddings_path, manifest_path


def test_embedding_provenance_accepts_consistent_artifacts(tmp_path: Path) -> None:
    manifest, arrays, sidecar, embeddings_path, _ = _fixture(tmp_path)

    validated = validate_embedding_provenance(
        arrays,
        manifest,
        embeddings_path=embeddings_path,
        sidecar=sidecar,
    )

    assert validated["num_rows"] == 2


def test_embedding_provenance_fails_closed_on_hard_mismatches(tmp_path: Path) -> None:
    manifest, arrays, sidecar, embeddings_path, _ = _fixture(tmp_path)

    bad_rows = dict(sidecar, num_rows=3)
    with pytest.raises(EvaluationError, match="row mismatch"):
        validate_embedding_provenance(
            arrays, manifest, embeddings_path=embeddings_path, sidecar=bad_rows
        )

    bad_hash = dict(sidecar, manifest_sha256="0" * 64)
    with pytest.raises(EvaluationError, match="different manifest"):
        validate_embedding_provenance(
            arrays, manifest, embeddings_path=embeddings_path, sidecar=bad_hash
        )

    reordered = dict(arrays)
    reordered["relative_path"] = np.array(["other/b.jpg", "dog/a.jpg"])
    with pytest.raises(EvaluationError, match="relative_path"):
        validate_embedding_provenance(
            reordered, manifest, embeddings_path=embeddings_path, sidecar=sidecar
        )


def test_embedding_sidecar_must_exist(tmp_path: Path) -> None:
    with pytest.raises(EvaluationError, match="Missing embeddings sidecar"):
        load_embeddings_sidecar(tmp_path / "missing.npz")


def test_checkpoint_provenance_rejects_seed_model_and_dimension_drift(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.csv"
    embeddings_path = tmp_path / "embeddings.npz"
    metadata = {
        "seed": 42,
        "manifest": str(manifest_path),
        "embeddings": str(embeddings_path),
        "model": {"model_name": "ViT-B-16", "pooled_dim": 3},
        "trainable_parameters": ["visual.proj"],
    }
    checkpoint = {"projection": torch.zeros(3, 4), "metadata": metadata}

    info = validate_checkpoint_provenance(
        checkpoint,
        seed=42,
        model_name="ViT-B-16",
        pooled_dim=3,
        manifest_path=manifest_path,
        embeddings_path=embeddings_path,
    )
    assert info["trainable_parameter_count"] == 12
    assert info["trainable_parameter_names"] == ["visual.proj"]

    with pytest.raises(EvaluationError, match="seed"):
        validate_checkpoint_provenance(
            checkpoint,
            seed=7,
            model_name="ViT-B-16",
            pooled_dim=3,
            manifest_path=manifest_path,
            embeddings_path=embeddings_path,
        )

    with pytest.raises(EvaluationError, match="model"):
        validate_checkpoint_provenance(
            checkpoint,
            seed=42,
            model_name="ViT-L-14",
            pooled_dim=3,
            manifest_path=manifest_path,
            embeddings_path=embeddings_path,
        )

    with pytest.raises(EvaluationError, match="input dim"):
        validate_checkpoint_provenance(
            checkpoint,
            seed=42,
            model_name="ViT-B-16",
            pooled_dim=6,
            manifest_path=manifest_path,
            embeddings_path=embeddings_path,
        )


def test_provenance_helpers_return_usable_values(tmp_path: Path) -> None:
    assert isinstance(peak_memory_bytes(), int)
    assert peak_memory_bytes() > 0
    assert isinstance(package_versions(("numpy", "definitely-not-installed")), dict)
    assert package_versions(("numpy",))["numpy"] is not None
    assert git_sha(tmp_path) == "unknown"