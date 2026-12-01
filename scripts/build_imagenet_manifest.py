#!/usr/bin/env python3
"""Build the deterministic ImageNet manifest for issue #4."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clip_unlearning.classes import build_class_index  # noqa: E402
from clip_unlearning.config import DataConfig  # noqa: E402
from clip_unlearning.data import (  # noqa: E402
    SamplingBudget,
    build_manifest,
    manifest_sha256,
    split_counts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/data.toml")
    parser.add_argument("--output", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--allow-shortfall", action="store_true")
    parser.add_argument(
        "--ghost",
        action="store_true",
        help="Use a 7-class, reduced-budget smoke manifest (not the issue #5 budget).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = DataConfig.from_toml(args.config)
    seed = args.seed if args.seed is not None else 42

    classes = build_class_index(
        config.root,
        expected_classes=config.expected_classes,
        validate_ontology=not args.ghost,
    )

    if args.ghost:
        dog = [info for info in classes if info.group == "dog"][:3]
        canid = [info for info in classes if info.group == "canid"][:2]
        other = [info for info in classes if info.group == "other"][:2]
        classes = tuple(dog + canid + other)
        budget = SamplingBudget(
            train_per_class=20,
            relearn_per_dog_class=5,
            tune_per_class=5,
            test_per_class=5,
        )
        default_output = ROOT / "data/manifests/ghost.csv"
    else:
        budget = SamplingBudget(
            train_per_class=config.train_per_class,
            relearn_per_dog_class=config.relearn_per_dog_class,
            tune_per_class=config.tune_per_class,
            test_per_class=config.test_per_class,
        )
        default_output = config.manifest_path

    output = Path(args.output).expanduser() if args.output else default_output
    result = build_manifest(
        config.root,
        classes,
        seed=seed,
        budget=budget,
        image_extensions=config.image_extensions,
        hash_size=config.phash_hash_size,
        highfreq_factor=config.phash_highfreq_factor,
        max_hamming=config.phash_max_hamming,
    )

    if result.shortfalls and not args.allow_shortfall:
        details = "\n".join(
            f"  {item['folder']} {item['split']}: missing {item['missing']}"
            for item in result.shortfalls[:20]
        )
        raise SystemExit(
            f"Manifest shortfall in {len(result.shortfalls)} class/split pairs. "
            "The local ImageNet copy is smaller than issue #5 assumes.\n"
            f"{details}\n"
            "Use --allow-shortfall only for an explicitly labelled ghost run."
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    result.manifest.to_csv(output, index=False)
    sidecar = {
        "seed": seed,
        "ghost": args.ghost,
        "budget": budget.__dict__,
        "num_rows": int(len(result.manifest)),
        "split_counts": split_counts(result.manifest),
        "manifest_sha256": manifest_sha256(result.manifest),
        "shortfalls": result.shortfalls,
        "skipped_count": len(result.skipped),
        "skipped": result.skipped,
        "source": "local ImageNet class-folder download",
        "license": "TODO: not provided by the local folder download",
        "synset_validation": "TODO: validate sorted folder names against official synset mapping",
    }
    output.with_suffix(".json").write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n")
    print(f"wrote {output} ({len(result.manifest)} rows)")
    print(f"sha256={sidecar['manifest_sha256']} splits={sidecar['split_counts']}")
    print(f"shortfalls={len(result.shortfalls)} skipped={len(result.skipped)}")


if __name__ == "__main__":
    main()
