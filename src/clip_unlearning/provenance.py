"""Provenance, resource, and evaluation-input validation helpers."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import resource
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .data import manifest_sha256
from .errors import EvaluationError

PACKAGE_DISTRIBUTIONS = (
    "numpy",
    "pandas",
    "scipy",
    "scikit-learn",
    "torch",
    "torchvision",
    "open_clip_torch",
    "Pillow",
)


def git_sha(repo_root: str | Path | None = None) -> str:
    """Return the current git SHA, or a clear marker when unavailable."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(repo_root).expanduser()) if repo_root is not None else None,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def package_versions(names: tuple[str, ...] = PACKAGE_DISTRIBUTIONS) -> dict[str, str | None]:
    """Record installed distribution versions; missing packages are explicit None."""
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def peak_memory_bytes() -> int:
    """Normalize ``ru_maxrss`` to bytes (macOS reports bytes, Linux KiB)."""
    raw = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return raw if sys.platform == "darwin" else raw * 1024


def load_embeddings_sidecar(path: str | Path) -> dict[str, Any]:
    """Load the JSON sidecar written next to an embeddings ``.npz`` file."""
    sidecar_path = Path(path).expanduser().with_suffix(".json")
    if not sidecar_path.is_file():
        raise EvaluationError(f"Missing embeddings sidecar: {sidecar_path}")
    try:
        payload = json.loads(sidecar_path.read_text())
    except json.JSONDecodeError as exc:
        raise EvaluationError(f"Invalid embeddings sidecar JSON: {sidecar_path}") from exc
    if not isinstance(payload, dict):
        raise EvaluationError(f"Embeddings sidecar is not a JSON object: {sidecar_path}")
    return payload


def validate_embedding_provenance(
    arrays: Mapping[str, np.ndarray],
    manifest: pd.DataFrame,
    *,
    embeddings_path: str | Path,
    sidecar: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Check shapes, row order, and manifest hash for cached embeddings.

    Hard mismatches fail closed because a mismatched cache would silently
    associate baseline/unlearned embeddings with the wrong labels or splits.
    """
    payload = dict(sidecar) if sidecar is not None else load_embeddings_sidecar(embeddings_path)
    required_sidecar = {"num_rows", "pooled_shape", "projected_shape", "manifest_sha256"}
    missing = sorted(required_sidecar - set(payload))
    if missing:
        raise EvaluationError(f"Embeddings sidecar is missing fields: {missing}")

    required_arrays = {"pooled", "projected", "relative_path", "class_idx", "group", "split"}
    missing_arrays = sorted(required_arrays - set(arrays))
    if missing_arrays:
        raise EvaluationError(f"Embeddings archive is missing arrays: {missing_arrays}")

    n_rows = len(manifest)
    if int(payload["num_rows"]) != n_rows:
        raise EvaluationError(
            f"Embeddings/manifest row mismatch: sidecar {payload['num_rows']} vs manifest {n_rows}"
        )
    if len(arrays["pooled"]) != n_rows or len(arrays["projected"]) != n_rows:
        raise EvaluationError("Embeddings arrays do not match the manifest row count")
    if list(payload["pooled_shape"]) != list(arrays["pooled"].shape):
        raise EvaluationError(
            f"Pooled shape mismatch: sidecar {payload['pooled_shape']} vs archive {list(arrays['pooled'].shape)}"
        )
    if list(payload["projected_shape"]) != list(arrays["projected"].shape):
        raise EvaluationError(
            "Projected shape mismatch: "
            f"sidecar {payload['projected_shape']} vs archive {list(arrays['projected'].shape)}"
        )

    actual_hash = manifest_sha256(manifest)
    if str(payload["manifest_sha256"]) != actual_hash:
        raise EvaluationError(
            "Embeddings were built from a different manifest: "
            f"sidecar {payload['manifest_sha256']} vs current {actual_hash}"
        )

    expected = {
        "relative_path": manifest["relative_path"].to_numpy(dtype=str),
        "class_idx": manifest["class_idx"].to_numpy(dtype=np.int64),
        "group": manifest["group"].to_numpy(dtype=str),
        "split": manifest["split"].to_numpy(dtype=str),
    }
    actual = {
        "relative_path": np.asarray(arrays["relative_path"]).astype(str),
        "class_idx": np.asarray(arrays["class_idx"]).astype(np.int64),
        "group": np.asarray(arrays["group"]).astype(str),
        "split": np.asarray(arrays["split"]).astype(str),
    }
    for column, expected_values in expected.items():
        if not np.array_equal(actual[column], expected_values):
            raise EvaluationError(f"Embeddings {column} order/content does not match the manifest")
    return payload


def validate_checkpoint_provenance(
    checkpoint: Mapping[str, Any],
    *,
    seed: int,
    model_name: str,
    pooled_dim: int,
    manifest_path: str | Path,
    embeddings_path: str | Path,
    expected_trainable_names: tuple[str, ...] = ("visual.proj",),
) -> dict[str, Any]:
    """Check checkpoint metadata and tensor shape against the evaluation run."""
    if not isinstance(checkpoint, Mapping):
        raise EvaluationError("Checkpoint payload must be a mapping")
    if "projection" not in checkpoint:
        raise EvaluationError("Checkpoint is missing the projection tensor")
    projection = checkpoint["projection"]
    if not hasattr(projection, "shape") or len(projection.shape) != 2:
        raise EvaluationError("Checkpoint projection is not a 2-D tensor")
    if int(projection.shape[0]) != int(pooled_dim):
        raise EvaluationError(
            f"Checkpoint projection input dim {projection.shape[0]} does not match pooled features {pooled_dim}"
        )

    metadata = checkpoint.get("metadata")
    if not isinstance(metadata, Mapping):
        raise EvaluationError("Checkpoint is missing provenance metadata")
    recorded_seed = metadata.get("seed")
    if recorded_seed is not None and int(recorded_seed) != int(seed):
        raise EvaluationError(
            f"Checkpoint seed {recorded_seed} does not match evaluation seed {seed}"
        )
    model_metadata = metadata.get("model")
    if isinstance(model_metadata, Mapping):
        recorded_model = model_metadata.get("model_name")
        if recorded_model is not None and str(recorded_model) != model_name:
            raise EvaluationError(
                f"Checkpoint model {recorded_model} does not match configured model {model_name}"
            )
        recorded_dim = model_metadata.get("pooled_dim")
        if recorded_dim is not None and int(recorded_dim) != int(pooled_dim):
            raise EvaluationError(
                f"Checkpoint pooled dim {recorded_dim} does not match configured {pooled_dim}"
            )

    names = metadata.get("trainable_parameters")
    if names is not None and list(names) != list(expected_trainable_names):
        raise EvaluationError(
            f"Checkpoint trainable parameters {list(names)} do not match expected "
            f"{list(expected_trainable_names)}"
        )

    for key, provided in (("manifest", manifest_path), ("embeddings", embeddings_path)):
        recorded = metadata.get(key)
        if recorded and provided:
            recorded_path = Path(str(recorded)).expanduser().resolve(strict=False)
            provided_path = Path(provided).expanduser().resolve(strict=False)
            if recorded_path != provided_path:
                raise EvaluationError(
                    f"Checkpoint {key} provenance mismatch: {recorded_path} vs {provided_path}"
                )

    return {
        "seed": int(seed),
        "trainable_parameter_names": list(names) if names is not None else list(expected_trainable_names),
        "trainable_parameter_count": int(projection.numel()),
    }
