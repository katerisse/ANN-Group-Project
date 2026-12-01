#!/usr/bin/env python3
"""Run projection-only NegGrad+ from cached pooled CLIP features."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clip_unlearning.config import BaseConfig, DataConfig  # noqa: E402
from clip_unlearning.embed import load_embeddings  # noqa: E402
from clip_unlearning.methods import NegGradPlusConfig, train_neggrad_plus  # noqa: E402
from clip_unlearning.model import load_model, text_tower_checksum  # noqa: E402
from clip_unlearning.probes import fit_probe_bundle, save_probes  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="configs/data.toml")
    parser.add_argument("--base-config", default="configs/base.toml")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--embeddings", default=None)
    parser.add_argument("--output", default="artifacts/checkpoints/neggrad.pt")
    parser.add_argument("--probes", default="artifacts/checkpoints/frozen_probes.joblib")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--random-init", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_config = DataConfig.from_toml(args.data_config)
    base_config = BaseConfig.from_toml(args.base_config)
    manifest_path = Path(args.manifest).expanduser() if args.manifest else data_config.manifest_path
    embeddings_path = Path(args.embeddings).expanduser() if args.embeddings else data_config.embeddings_path
    seed = args.seed if args.seed is not None else base_config.seed

    arrays = load_embeddings(embeddings_path)
    pooled = arrays["pooled"]
    projected = arrays["projected"]
    splits = arrays["split"]
    groups = arrays["group"]
    class_idx = arrays["class_idx"]
    if not (len(pooled) == len(projected) == len(splits) == len(groups) == len(class_idx)):
        raise SystemExit("Embedding arrays have inconsistent lengths; rebuild embeddings.")

    bundle = load_model(
        model_name=base_config.model_name,
        pretrained=None if args.random_init else base_config.pretrained,
        device=args.device or base_config.device,
        init_seed=seed if args.random_init else None,
    )
    projection = bundle.projection_tensor()
    if projection.shape[0] != pooled.shape[-1]:
        raise SystemExit(
            f"Projection input dim {projection.shape[0]} does not match pooled features {pooled.shape}"
        )

    train_cfg = base_config.train
    if args.steps is not None:
        train_cfg = replace(train_cfg, steps=args.steps)
    if args.batch_size is not None:
        train_cfg = replace(train_cfg, batch_size=args.batch_size)
    if args.lr is not None:
        train_cfg = replace(train_cfg, lr=args.lr)

    tune_mask = splits == "tune"
    dog_tune_mask = tune_mask & (groups == "dog")
    retain_tune_mask = tune_mask & (groups != "dog")
    if dog_tune_mask.sum() < 2 or retain_tune_mask.sum() < 2:
        raise SystemExit("Need at least two dog and two retain tune images to fit frozen probes")

    frozen_probes = fit_probe_bundle(
        projected[tune_mask],
        dog_labels=(groups[tune_mask] == "dog").astype(int),
        retain_embeddings=projected[retain_tune_mask],
        retain_labels=class_idx[retain_tune_mask],
        seed=seed,
    )
    probes_path = Path(args.probes).expanduser()
    save_probes(frozen_probes, probes_path)

    dog_indices = np.where((splits == "forget_train") & (groups == "dog"))[0]
    retain_indices = np.where((splits == "retain_train") & (groups != "dog"))[0]
    if len(dog_indices) == 0 or len(retain_indices) == 0:
        raise SystemExit("Manifest/embedding subset has no forget_train dog or retain_train images")

    text_before = text_tower_checksum(bundle.model)
    started = time.perf_counter()
    result = train_neggrad_plus(
        pooled=pooled,
        dog_indices=dog_indices,
        retain_indices=retain_indices,
        retain_labels=class_idx[retain_indices],
        dog_probe=frozen_probes.dog,
        retain_probe=frozen_probes.retain,
        initial_projection=projection,
        config=NegGradPlusConfig(
            alpha=train_cfg.alpha,
            lambda_retain=train_cfg.lambda_retain,
            lambda_anchor=train_cfg.lambda_anchor,
            steps=train_cfg.steps,
            batch_size=train_cfg.batch_size,
            lr=train_cfg.lr,
            log_every=train_cfg.log_every,
        ),
        seed=seed,
        device=str(bundle.device),
    )
    runtime = time.perf_counter() - started
    text_after = text_tower_checksum(bundle.model)
    if text_before != text_after:
        raise SystemExit("Text tower checksum changed during projection-only training")

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "projection": result.projection.cpu(),
        "metadata": {
            "seed": seed,
            "method": train_cfg.method,
            "config": train_cfg.__dict__,
            "manifest": str(manifest_path),
            "embeddings": str(embeddings_path),
            "model": dict(bundle.metadata),
            "text_state_sha256_before": text_before,
            "text_state_sha256_after": text_after,
            "trainable_parameters": bundle.trainable_parameter_names(),
            "train_indices": {"dog": int(len(dog_indices)), "retain": int(len(retain_indices))},
            "runtime_seconds": runtime,
            "history": result.history,
        },
    }
    torch.save(payload, output)
    print(f"wrote {output} ({train_cfg.steps} steps, {runtime:.1f}s)")
    print(f"wrote {probes_path}; text tower unchanged ({text_before[:12]}...)")


if __name__ == "__main__":
    main()
