#!/usr/bin/env python3
"""Train the baseline CNN arm with dog images included."""

from __future__ import annotations

import argparse
from pathlib import Path

from cnn_unlearning.train import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/cnn_unlearning/base.json"),
    )
    args = parser.parse_args()
    run_training("none", args.seed, args.config, args.root, args.manifest)


if __name__ == "__main__":
    main()
