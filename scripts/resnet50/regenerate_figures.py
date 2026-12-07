#!/usr/bin/env python3
"""Regenerate the committed ResNet50 Phase 2 figures from saved metrics files.

Inputs are the four ``phase2_metrics.json`` files produced by
``projects/resnet_unlearn_manifest/evaluate_phase2.py`` (see
``results/resnet50-results/metrics/README.md``). Figures are drawn by
``projects/resnet_unlearn_manifest/plot_phase2.py``; nothing is re-evaluated and
no model or dataset is needed.

    python scripts/resnet50/regenerate_figures.py            # write figures/resnet50-results/
    python scripts/resnet50/regenerate_figures.py --check    # regenerate to a temp dir and compare

``--check`` does not modify anything. It reports, for every figure, whether the
regenerated PNG has the same size and how far its pixels are from the committed
one. Exact equality is expected only with the same matplotlib and fonts that
made the committed images; a small mean difference with different fonts is not
by itself a failure of the data, so inspect any file that is reported.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PLOTTER = REPO / "projects" / "resnet_unlearn_manifest" / "plot_phase2.py"
FIGURES = (
    "figure1_per_breed.png",
    "figure2_confusion.png",
    "figure3_retention.png",
    "figure4_dog_mass.png",
    "figure5_heatmaps.png",
)
# (metrics sub-path under --metrics-root, plot_phase2 --mode, output sub-path under --out-root)
# Full-backbone figures sit under full_backbone/ and head-only figures under
# head_only/, matching the committed submission layout.
RUNS = (
    ("full_backbone/val_tune", "full_backbone", "full_backbone/val_tune"),
    ("full_backbone/val_test", "full_backbone", "full_backbone/val_test"),
    ("head_only/val_tune", "head_only", "head_only/val_tune"),
    ("head_only/val_test", "head_only", "head_only/val_test"),
)


def _render(metrics_root: Path, out_root: Path) -> None:
    for metrics_sub, mode, out_sub in RUNS:
        subprocess.run(
            [
                sys.executable, str(PLOTTER),
                "--metrics", str(metrics_root / metrics_sub / "phase2_metrics.json"),
                "--out-dir", str(out_root / out_sub),
                "--mode", mode,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )


def _compare(committed: Path, fresh: Path):
    import numpy as np
    from PIL import Image

    a = np.asarray(Image.open(committed).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(fresh).convert("RGB"), dtype=np.int16)
    if a.shape != b.shape:
        return None, a.shape, b.shape
    return float(np.abs(a - b).mean()), a.shape, b.shape


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics-root", type=Path, default=REPO / "results/resnet50-results/metrics")
    parser.add_argument("--out-root", type=Path, default=REPO / "figures/resnet50-results")
    parser.add_argument("--check", action="store_true",
                        help="regenerate into a temp dir and compare with --out-root; write nothing")
    parser.add_argument("--max-mean-diff", type=float, default=1.0,
                        help="--check fails if a figure's mean abs pixel difference (0-255) exceeds this")
    args = parser.parse_args(argv)

    missing = [
        str(args.metrics_root / sub / "phase2_metrics.json")
        for sub, _, _ in RUNS
        if not (args.metrics_root / sub / "phase2_metrics.json").is_file()
    ]
    if missing:
        print("Missing metrics files (see results/resnet50-results/metrics/README.md):", file=sys.stderr)
        for path in missing:
            print(f"  {path}", file=sys.stderr)
        return 2

    if not args.check:
        _render(args.metrics_root, args.out_root)
        print(f"Wrote {len(RUNS) * len(FIGURES)} figures under {args.out_root}")
        return 0

    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        _render(args.metrics_root, Path(tmp))
        for _, _, out_sub in RUNS:
            for name in FIGURES:
                committed = args.out_root / out_sub / name
                if not committed.is_file():
                    print(f"MISSING  {out_sub}/{name} (not committed)")
                    failures += 1
                    continue
                diff, shape_a, shape_b = _compare(committed, Path(tmp) / out_sub / name)
                if diff is None:
                    print(f"SIZE     {out_sub}/{name}: committed {shape_a} vs regenerated {shape_b}")
                    failures += 1
                elif diff == 0:
                    print(f"IDENTICAL {out_sub}/{name}")
                elif diff <= args.max_mean_diff:
                    print(f"CLOSE    {out_sub}/{name}: mean abs diff {diff:.3f} (<= {args.max_mean_diff})")
                else:
                    print(f"DIFFERS  {out_sub}/{name}: mean abs diff {diff:.3f}")
                    failures += 1
    print("check passed" if not failures else f"check FAILED: {failures} figure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
