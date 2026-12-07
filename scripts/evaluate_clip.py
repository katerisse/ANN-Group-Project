#!/usr/bin/env python3
"""Evaluate baseline vs unlearned CLIP embeddings on the held-out test split."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clip_unlearning.config import BaseConfig, DataConfig  # noqa: E402
from clip_unlearning.data import load_manifest, manifest_sha256  # noqa: E402
from clip_unlearning.embed import load_embeddings  # noqa: E402
from clip_unlearning.evaluation import (  # noqa: E402
    EvalContext,
    compute_evaluation_rows,
    group_test_sample_sizes,
)
from clip_unlearning.hashing import sha256_file  # noqa: E402
from clip_unlearning.model import load_model  # noqa: E402
from clip_unlearning.probes import load_probes  # noqa: E402
from clip_unlearning.provenance import (  # noqa: E402
    git_sha,
    package_versions,
    peak_memory_bytes,
    validate_checkpoint_provenance,
    validate_embedding_provenance,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="configs/data.toml")
    parser.add_argument("--base-config", default="configs/base.toml")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--embeddings", default=None)
    parser.add_argument("--checkpoint", default="artifacts/checkpoints/neggrad.pt")
    parser.add_argument("--probes", default="artifacts/checkpoints/frozen_probes.joblib")
    parser.add_argument("--output", default="results/tables/main_seed42.csv")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--bootstrap-samples", type=int, default=None)
    parser.add_argument("--random-init", action="store_true")
    return parser.parse_args()


def main() -> None:
    program_started = time.perf_counter()
    args = parse_args()
    data_config = DataConfig.from_toml(args.data_config)
    base_config = BaseConfig.from_toml(args.base_config)
    manifest_path = Path(args.manifest).expanduser() if args.manifest else data_config.manifest_path
    embeddings_path = Path(args.embeddings).expanduser() if args.embeddings else data_config.embeddings_path
    checkpoint_path = Path(args.checkpoint).expanduser()
    seed = args.seed if args.seed is not None else base_config.seed
    n_boot = args.bootstrap_samples or base_config.eval.bootstrap_samples

    if not manifest_path.is_file():
        raise SystemExit(f"Missing manifest: {manifest_path}. Run build_imagenet_manifest.py first.")
    if not checkpoint_path.is_file():
        raise SystemExit(f"Missing checkpoint: {checkpoint_path}. Run train_clip.py first.")
    manifest = load_manifest(manifest_path)
    arrays = load_embeddings(embeddings_path)
    embeddings_sidecar = validate_embedding_provenance(
        arrays,
        manifest,
        embeddings_path=embeddings_path,
    )
    baseline, pooled = arrays["projected"], arrays["pooled"]
    splits, groups, class_idx = arrays["split"], arrays["group"], arrays["class_idx"]
    relative_paths = arrays["relative_path"]

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint_info = validate_checkpoint_provenance(
        checkpoint,
        seed=seed,
        model_name=base_config.model_name,
        pooled_dim=pooled.shape[-1],
        manifest_path=manifest_path,
        embeddings_path=embeddings_path,
    )
    projection = checkpoint["projection"].float()
    if projection.shape[0] != pooled.shape[-1]:
        raise SystemExit("Checkpoint projection does not match cached pooled feature dimension")

    device = args.device or base_config.device
    with torch.no_grad():
        unlearned = (
            F.normalize(torch.as_tensor(pooled, dtype=torch.float32) @ projection, dim=-1).cpu().numpy()
        )

    bundle = load_model(
        model_name=base_config.model_name,
        pretrained=None if args.random_init else base_config.pretrained,
        device=device,
        init_seed=seed if args.random_init else None,
    )
    text = bundle.text_embeddings(["a photo of a dog", "a photo of an animal"]).float().cpu().numpy()
    scale = float(getattr(bundle.model, "logit_scale", torch.tensor(100.0)).exp().item())

    eval_started = time.perf_counter()
    context = EvalContext(
        baseline=baseline,
        unlearned=unlearned,
        splits=splits,
        groups=groups,
        class_idx=class_idx,
        probes=load_probes(args.probes),
        dog_text=text[0],
        other_text=text[1],
        logit_scale=scale,
        config=base_config,
        seed=seed,
        n_boot=n_boot,
        relative_paths=relative_paths,
    )
    rows = compute_evaluation_rows(context)
    eval_runtime = time.perf_counter() - eval_started
    total_runtime = time.perf_counter() - program_started

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output, index=False)
    checkpoint_metadata = checkpoint.get("metadata", {})
    memory = peak_memory_bytes()
    sidecar = {
        "sidecar_schema_version": 2,
        "seed": seed,
        "git_sha": git_sha(ROOT),
        "package_versions": package_versions(),
        "dataset_path": str(data_config.root),
        "manifest": str(manifest_path),
        "manifest_sha256": manifest_sha256(manifest),
        "embeddings": str(embeddings_path),
        "embeddings_sidecar": str(embeddings_path.with_suffix(".json")),
        "embeddings_manifest_sha256": embeddings_sidecar["manifest_sha256"],
        "embeddings_num_rows": embeddings_sidecar["num_rows"],
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_metadata": checkpoint_metadata,
        "trainable_parameters": {
            "names": checkpoint_info["trainable_parameter_names"],
            "count": checkpoint_info["trainable_parameter_count"],
        },
        "bootstrap_samples": n_boot,
        "ci": base_config.eval.ci,
        "group_test_sample_sizes": group_test_sample_sizes(splits, groups),
        "eval_runtime_seconds": eval_runtime,
        "total_runtime_seconds": total_runtime,
        "peak_memory_bytes": memory,
        "peak_memory_mib": memory / (1024 * 1024),
        "device": device,
        "limitations": [
            "LAION pretraining contains ImageNet-like classes; this is not a clean holdout.",
            "Sorted folder names are used as the class index; synset validation is TODO.",
            "Frozen probes are diagnostic only; fresh probes are trained after unlearning.",
            "Headline CIs resample evaluation rows; models and probes are not refitted.",
            "Group rows are conditional on the sampled test classes/images; the full ontology has only 7 canid classes.",
            "Dog-group probe accuracy is sensitivity, not breed accuracy; canid/other probe accuracy is specificity.",
            "Retain top-1 accuracy for canid/other is subgroup accuracy of an all-retain probe, not a group-only classifier.",
            "Within-group retrieval is easier for groups with fewer classes and is not directly comparable across groups.",
            "Zero-shot dog probability/rank uses one prompt pair and is not a calibrated dog detector.",
            "Group embedding drift is descriptive and is not a causal measure of information removal.",
            "Effective-rank CIs are seed-level only; sample-level bounds are intentionally NaN.",
            "MMD, CKA, and Procrustes are deferred and are not reported in this table.",
            "Figures are TODO; the numeric table is the headline artifact.",
        ],
    }
    output.with_suffix(".json").write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")
    print(f"wrote {output} ({len(frame)} metrics)")


if __name__ == "__main__":
    main()
