"""Cached pooled and projected CLIP embeddings for a manifest."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .data import load_manifest, manifest_sha256
from .model import ModelBundle
from .preprocess import image_to_batch


@dataclass
class EmbedResult:
    pooled: np.ndarray
    projected: np.ndarray
    relative_paths: np.ndarray
    failures: list[dict[str, str]]


def embed_manifest(
    bundle: ModelBundle,
    manifest: pd.DataFrame,
    *,
    image_root: str | Path,
    batch_size: int = 64,
    limit: int | None = None,
    progress: bool = True,
) -> EmbedResult:
    """Embed every manifest image using frozen OpenCLIP features."""
    root = Path(image_root).expanduser()
    records = manifest if limit is None else manifest.head(limit).reset_index(drop=True)
    if records.empty:
        raise ValueError("Manifest is empty")

    pooled_batches: list[np.ndarray] = []
    projected_batches: list[np.ndarray] = []
    path_batches: list[str] = []
    failures: list[dict[str, str]] = []

    iterator = range(0, len(records), batch_size)
    if progress:
        iterator = tqdm(iterator, desc="embed", unit="batch")
    for start in iterator:
        chunk = records.iloc[start : start + batch_size]
        tensors: list[torch.Tensor] = []
        kept: list[int] = []
        for row_idx, row in chunk.iterrows():
            path = root / str(row["relative_path"])
            try:
                tensors.append(image_to_batch(path, bundle.preprocess))
                kept.append(row_idx)
            except Exception as exc:  # noqa: BLE001 - report and continue the ghost run
                failures.append({"relative_path": str(row["relative_path"]), "error": f"{type(exc).__name__}: {exc}"})

        if not tensors:
            continue
        batch = torch.cat(tensors, dim=0).to(bundle.device)
        pooled = bundle.pooled_features(batch)
        projected = bundle.projected_embeddings(batch, normalize=True)
        pooled_batches.append(pooled.float().cpu().numpy())
        projected_batches.append(projected.float().cpu().numpy())
        path_batches.extend(str(records.iloc[idx]["relative_path"]) for idx in kept)

    if not pooled_batches:
        raise RuntimeError(f"No images could be embedded; {len(failures)} failures")

    return EmbedResult(
        pooled=np.concatenate(pooled_batches, axis=0),
        projected=np.concatenate(projected_batches, axis=0),
        relative_paths=np.asarray(path_batches),
        failures=failures,
    )


def save_embeddings(
    result: EmbedResult,
    manifest: pd.DataFrame,
    output: str | Path,
    *,
    metadata: dict[str, object],
    limit: int | None = None,
) -> dict[str, object]:
    """Persist embeddings and sidecar metadata for reproducibility."""
    output = Path(output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    records = manifest if limit is None else manifest.head(limit).reset_index(drop=True)
    if len(records) != len(result.relative_paths):
        raise ValueError(
            f"Embedding/manifest row mismatch: {len(result.relative_paths)} vs {len(records)}. "
            "Rebuild the manifest or rerun without skipped images."
        )

    sidecar = dict(metadata)
    sidecar.update(
        {
            "num_rows": int(len(records)),
            "pooled_shape": list(result.pooled.shape),
            "projected_shape": list(result.projected.shape),
            "manifest_sha256": manifest_sha256(manifest),
            "decode_failures": result.failures,
        }
    )
    np.savez_compressed(
        output,
        pooled=result.pooled.astype(np.float32),
        projected=result.projected.astype(np.float32),
        relative_path=result.relative_paths.astype(str),
        class_idx=records["class_idx"].to_numpy(dtype=np.int64),
        group=records["group"].to_numpy(dtype=str),
        split=records["split"].to_numpy(dtype=str),
    )
    sidecar_path = output.with_suffix(".json")
    sidecar_path.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")
    return sidecar


def load_embeddings(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(Path(path).expanduser(), allow_pickle=False) as data:
        return {key: data[key] for key in data.files}
