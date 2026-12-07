#!/usr/bin/env python3
"""Regenerate ResNet phase-2 figures (Figures 1-5) from a saved metrics JSON.

Self-contained Colab-friendly script (no repo imports). It reproduces the
phase2 figure layout and fixes the caption so it does not claim a frozen
backbone for full-backbone runs.

Usage (Colab):
    # 1) Upload/copy your metrics JSON (e.g. phase2_metrics.json) to Colab.
    # 2) Install deps if needed:  pip -q install matplotlib
    # 3) Run:
    !python regenerate_resnet_phase2_figures_colab.py \
        --metrics /content/phase2_metrics.json \
        --out-dir /content/resnet_figures \
        --mode full_backbone

`--mode` controls the caption label:
  - full_backbone: backbone was fine-tuned (feature drift possible, not measured here)
  - head_only:     backbone frozen (feature drift not expected)
  - auto:          neutral caption (safe default when mode is unknown)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GROUPS = ("dog", "wild_canid", "extended_canid", "appliance", "control")
PREDICTED_GROUPS = ("dog", "canid", "other")
GROUP_LABELS = {
    "dog": "dog",
    "wild_canid": "wild canid",
    "extended_canid": "ext. canid",
    "appliance": "appliance",
    "control": "control",
}
COLORS = {"dog": "#d95f02", "canid": "#7570b3", "other": "#1b9e77"}


def caption(report: dict, mode: str, note: str | None = None) -> str:
    split = report.get("settings", {}).get("eval_split", "unknown split")
    if mode == "head_only":
        mode_label = "head-only (frozen backbone)"
    elif mode == "full_backbone":
        mode_label = "full-backbone fine-tune"
    else:
        mode_label = "unlearning run"

    parts = [
        f"Split: {split}",
        f"original vs saved unlearned ResNet50 ({mode_label})",
        "prediction-space metrics only; feature-space drift not measured",
    ]
    if note:
        parts.append(note)
    return " | ".join(parts)


def _finish(fig, report: dict, out_path: Path, mode: str, note: str | None) -> Path:
    fig.text(0.02, 0.035, caption(report, mode, note), fontsize=8, color="#444444")
    fig.subplots_adjust(bottom=0.16, left=0.30, right=0.95, top=0.89, wspace=0.35)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def figure1_per_breed(report: dict, out_dir: Path, mode: str, note: str | None) -> Path:
    """Figure 1: paired before/after exact top-1 for each dog breed."""
    before = {k: v for k, v in report["before"]["per_class"].items() if v["group"] == "dog"}
    after = report["after"]["per_class"]
    names = sorted(before, key=lambda name: before[name]["top1"] - after[name]["top1"])
    fig, ax = plt.subplots(figsize=(8, 7))
    positions = list(range(len(names)))
    ax.barh([p + 0.2 for p in positions], [before[n]["top1"] for n in names],
            height=0.4, label="before", color="#4c72b0")
    ax.barh([p - 0.2 for p in positions], [after[n]["top1"] for n in names],
            height=0.4, label="after", color="#dd8452")
    ax.set_yticks(positions, [n.replace("_", " ") for n in names])
    ax.set_xlim(0, 1)
    ax.set_xlabel("exact top-1 accuracy")
    ax.set_title("Figure 1: dog-breed forgetting (paired before / after)")
    ax.legend(loc="lower right", fontsize=8)
    return _finish(fig, report, out_dir / "figure1_per_breed.png", mode, note)


def figure2_confusion(report: dict, out_dir: Path, mode: str, note: str | None) -> Path:
    """Figure 2: predicted dog/canid/other fractions for each true group."""
    groups = [g for g in GROUPS if g in report["before"]["confusion_fractions"]]
    fig, ax = plt.subplots(figsize=(8, 6))
    for index, state in enumerate(("before", "after")):
        fractions = report[state]["confusion_fractions"]
        bottoms = {g: 0.0 for g in groups}
        for key in PREDICTED_GROUPS:
            values = [fractions[g][key] for g in groups]
            ax.barh(
                [index * len(groups) + i for i in range(len(groups))],
                values,
                left=[bottoms[g] for g in groups],
                color=COLORS[key],
                label=key if index == 0 else None,
            )
            for g, value in zip(groups, values):
                bottoms[g] += value
    labels = [f"{GROUP_LABELS[g]}\n{state}" for state in ("before", "after") for g in groups]
    ticks = [index * len(groups) + i for index in range(2) for i in range(len(groups))]
    ax.set_yticks(ticks, labels)
    ax.set_xlim(0, 1)
    ax.set_xlabel("fraction of predictions")
    ax.set_title("Figure 2: dog / canid / other predictions by true group")
    ax.legend(loc="lower right", fontsize=8)
    return _finish(fig, report, out_dir / "figure2_confusion.png", mode, note)


def figure3_retention(report: dict, out_dir: Path, mode: str, note: str | None) -> Path:
    """Figure 3: appliance/control confidence dumbbells with top-1 annotated."""
    names = [
        name for name, record in report["before"]["per_class"].items()
        if record["group"] in ("appliance", "control")
    ]
    fig, ax = plt.subplots(figsize=(8, 7))
    positions = list(range(len(names)))
    for position, name in zip(positions, names):
        before = report["before"]["per_class"][name]
        after = report["after"]["per_class"][name]
        ax.plot(
            [before["mean_confidence"], after["mean_confidence"]],
            [position, position],
            marker="o",
            color="#555555",
            linewidth=1,
            alpha=0.7,
        )
        ax.text(before["mean_confidence"], position + 0.16,
                f"{before['top1']:.2f}", fontsize=7, ha="center", color="#4c72b0")
        ax.text(after["mean_confidence"], position - 0.24,
                f"{after['top1']:.2f}", fontsize=7, ha="center", color="#dd8452")
    ax.set_yticks(positions, [name.replace("_", " ") for name in names])
    ax.set_xlim(0, 1)
    ax.set_xlabel("mean true-class confidence (blue=before top-1, orange=after top-1)")
    ax.set_title("Figure 3: appliance and control retention")
    return _finish(fig, report, out_dir / "figure3_retention.png", mode, note)


def figure4_dog_mass(report: dict, out_dir: Path, mode: str, note: str | None) -> Path:
    """Figure 4: mean probability mass assigned to dog classes by group."""
    groups = [g for g in GROUPS if g in report["before"]["dog_probability_mass"]]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.38
    positions = list(range(len(groups)))
    for offset, state, color in ((0.0, "before", "#4c72b0"), (width, "after", "#dd8452")):
        values = [report[state]["dog_probability_mass"][g] for g in groups]
        ax.bar([p + offset for p in positions], values, width, label=state, color=color)
    ax.set_xticks([p + width / 2 for p in positions], [GROUP_LABELS[g] for g in groups])
    ax.set_ylabel("mean dog-class probability mass")
    ax.set_title("Figure 4: probability mass assigned to dogs by true group")
    ax.legend(fontsize=8)
    return _finish(fig, report, out_dir / "figure4_dog_mass.png", mode, note)


def figure5_heatmaps(report: dict, out_dir: Path, mode: str, note: str | None) -> Path:
    """Figure 5: before/after confusion counts, true group x predicted group."""
    groups = [g for g in GROUPS if g in report["before"]["confusion_counts"]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
    for axis, state in zip(axes, ("before", "after")):
        counts = report[state]["confusion_counts"]
        matrix = [[counts[g][key] for key in PREDICTED_GROUPS] for g in groups]
        image = axis.imshow(matrix, cmap="Blues")
        axis.set_xticks(range(len(PREDICTED_GROUPS)), PREDICTED_GROUPS)
        axis.set_yticks(range(len(groups)), [GROUP_LABELS[g] for g in groups])
        axis.set_title(state)
        for row, values in enumerate(matrix):
            for column, value in enumerate(values):
                axis.text(column, row, str(value), ha="center", va="center", fontsize=9)
        fig.colorbar(image, ax=axis, shrink=0.8)
    fig.suptitle("Figure 5: confusion counts (true group x predicted group)")
    return _finish(fig, report, out_dir / "figure5_heatmaps.png", mode, note)


def plot_all(report: dict, out_dir: Path, mode: str = "auto", note: str | None = None) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        figure1_per_breed(report, out_dir, mode, note),
        figure2_confusion(report, out_dir, mode, note),
        figure3_retention(report, out_dir, mode, note),
        figure4_dog_mass(report, out_dir, mode, note),
        figure5_heatmaps(report, out_dir, mode, note),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True, help="Path to phase2_metrics.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to write figures")
    parser.add_argument(
        "--mode",
        choices=("auto", "head_only", "full_backbone"),
        default="auto",
        help="Run type for caption text (default: auto/neutral)",
    )
    parser.add_argument("--note", default=None, help="Optional extra note appended to caption")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = json.loads(args.metrics.read_text(encoding="utf-8"))
    paths = plot_all(report, args.out_dir, mode=args.mode, note=args.note)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
