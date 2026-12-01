#!/usr/bin/env python3
"""Evaluate baseline vs unlearned CLIP embeddings on the held-out test split."""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clip_unlearning.config import BaseConfig, DataConfig  # noqa: E402
from clip_unlearning.embed import load_embeddings  # noqa: E402
from clip_unlearning.evaluation import EvalContext, compute_evaluation_rows  # noqa: E402
from clip_unlearning.model import load_model  # noqa: E402
from clip_unlearning.probes import load_probes  # noqa: E402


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
    args = parse_args()
    data_config = DataConfig.from_toml(args.data_config)
    base_config = BaseConfig.from_toml(args.base_config)
    embeddings_path = Path(args.embeddings).expanduser() if args.embeddings else data_config.embeddings_path
    seed = args.seed if args.seed is not None else base_config.seed
    n_boot = args.bootstrap_samples or base_config.eval.bootstrap_samples

    arrays = load_embeddings(embeddings_path)
    baseline, pooled = arrays["projected"], arrays["pooled"]
    splits, groups, class_idx = arrays["split"], arrays["group"], arrays["class_idx"]
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    projection = checkpoint["projection"].float()
    if projection.shape[0] != pooled.shape[-1]:
        raise SystemExit("Checkpoint projection does not match cached pooled feature dimension")

    device = args.device or base_config.device
    with torch.no_grad():
        unlearned = (
            F.normalize(torch.as_tensor(pooled, dtype=torch.float32) @ projection, dim=-1).cpu().numpy()
        )
    if (splits == "test").sum() == 0:
        raise SystemExit("Evaluation requires a populated test split")

    bundle = load_model(
        model_name=base_config.model_name,
        pretrained=None if args.random_init else base_config.pretrained,
        device=device,
        init_seed=seed if args.random_init else None,
    )
    text = bundle.text_embeddings(["a photo of a dog", "a photo of an animal"]).float().cpu().numpy()
    scale = float(getattr(bundle.model, "logit_scale", torch.tensor(100.0)).exp().item())

    started = time.perf_counter()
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
    )
    rows = compute_evaluation_rows(context)
    runtime = time.perf_counter() - started

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output, index=False)
    sidecar = {
        "seed": seed,
        "checkpoint": str(args.checkpoint),
        "checkpoint_metadata": checkpoint.get("metadata", {}),
        "manifest": str(Path(args.manifest).expanduser()) if args.manifest else None,
        "embeddings": str(embeddings_path),
        "bootstrap_samples": n_boot,
        "ci": base_config.eval.ci,
        "eval_runtime_seconds": runtime,
        "peak_memory_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "device": device,
        "limitations": [
            "LAION pretraining contains ImageNet-like classes; this is not a clean holdout.",
            "Sorted folder names are used as the class index; synset validation is TODO.",
            "Frozen probes are diagnostic only; fresh probes are trained after unlearning.",
            "Figures are TODO; the numeric table is the headline artifact.",
        ],
    }
    output.with_suffix(".json").write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")
    print(f"wrote {output} ({len(frame)} metrics)")


if __name__ == "__main__":
    main()
