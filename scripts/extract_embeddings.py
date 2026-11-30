#!/usr/bin/env python3
"""Cache pooled and projected OpenCLIP embeddings for a manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clip_unlearning.config import BaseConfig, DataConfig  # noqa: E402
from clip_unlearning.data import load_manifest  # noqa: E402
from clip_unlearning.embed import embed_manifest, save_embeddings  # noqa: E402
from clip_unlearning.model import load_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-config", default="configs/data.toml")
    parser.add_argument("--base-config", default="configs/base.toml")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--random-init", action="store_true", help="Smoke test without checkpoint download")
    parser.add_argument("--record-checksum", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_config = DataConfig.from_toml(args.data_config)
    base_config = BaseConfig.from_toml(args.base_config)
    manifest_path = Path(args.manifest).expanduser() if args.manifest else data_config.manifest_path
    output = Path(args.output).expanduser() if args.output else data_config.embeddings_path
    if not manifest_path.is_file():
        raise SystemExit(f"Missing manifest: {manifest_path}. Run build_imagenet_manifest.py first.")

    seed = args.seed if args.seed is not None else base_config.seed
    pretrained = None if args.random_init else base_config.pretrained
    bundle = load_model(
        model_name=base_config.model_name,
        pretrained=pretrained,
        device=args.device or base_config.device,
        record_checksum=args.record_checksum and not args.random_init,
        init_seed=seed if args.random_init else None,
    )
    manifest = load_manifest(manifest_path)
    result = embed_manifest(
        bundle,
        manifest,
        image_root=data_config.root,
        batch_size=args.batch_size,
        limit=args.limit,
    )
    metadata = dict(bundle.metadata)
    metadata.update({"seed": seed, "manifest": str(manifest_path), "limit": args.limit})
    sidecar = save_embeddings(result, manifest, output, metadata=metadata, limit=args.limit)
    print(f"wrote {output}: pooled={sidecar['pooled_shape']} projected={sidecar['projected_shape']}")
    if result.failures:
        print(f"warning: {len(result.failures)} image decode failures")


if __name__ == "__main__":
    main()
