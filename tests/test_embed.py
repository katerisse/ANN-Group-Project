from pathlib import Path

import numpy as np

from clip_unlearning.classes import build_class_index
from clip_unlearning.data import SamplingBudget, build_manifest
from clip_unlearning.embed import embed_manifest, load_embeddings, save_embeddings
from helpers import make_jpeg


def test_embed_and_save_roundtrip(tmp_path: Path, random_bundle) -> None:
    for offset, folder in enumerate(("chihuahua", "timber_wolf", "tench")):
        for index in range(6):
            make_jpeg(tmp_path / folder / f"{index:03d}.jpg", seed=50 * offset + index)
    classes = build_class_index(tmp_path, expected_classes=3, validate_ontology=False)
    manifest = build_manifest(
        tmp_path,
        classes,
        seed=1,
        budget=SamplingBudget(1, 1, 1, 1),
    ).manifest

    result = embed_manifest(
        random_bundle,
        manifest,
        image_root=tmp_path,
        batch_size=4,
        limit=8,
        progress=False,
    )
    assert tuple(result.pooled.shape) == (8, 768)
    assert tuple(result.projected.shape) == (8, 512)
    assert np.allclose(np.linalg.norm(result.projected, axis=1), 1.0, atol=1e-5)

    output = tmp_path / "embeddings.npz"
    sidecar = save_embeddings(
        result,
        manifest,
        output,
        metadata={"model_name": "ViT-B-16", "pretrained": None},
        limit=8,
    )
    assert sidecar["num_rows"] == 8
    loaded = load_embeddings(output)
    assert tuple(loaded["pooled"].shape) == (8, 768)
    assert tuple(loaded["projected"].shape) == (8, 512)
    assert output.with_suffix(".json").exists()
