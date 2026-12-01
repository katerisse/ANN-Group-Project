#!/usr/bin/env python3
"""Phase 2 evaluation for the saved #74 unlearned ResNet50 (issue #79).

Compares the original ImageNet ResNet50 with the saved unlearned model in
**prediction space**. The #74 backbone is frozen, so avg_pool features are
identical and feature-space probes would measure zero by construction.

Reuses the manifest/image helpers from unlearn.py rather than duplicating them.
The generic Phase 1/2 plotter in #72 is a separate script; this one writes the
compact JSON that plot_phase2.py reads.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from unlearn import (
    _git_sha,
    build_model,
    evaluate,
    iter_image_batches,
    load_rows,
    select_image_rows,
    select_rows,
)

# #64 pre-registered selected classes. Not all appear in every manifest (e.g.
# the #67 100-class subset contains only a fraction); missing classes are
# reported explicitly rather than silently dropped.
EXPECTED_SELECTED = {
    "wild_canid": [
        "timber_wolf", "white_wolf", "red_wolf", "coyote", "dingo", "dhole",
    ],
    "extended_canid": [
        "African_hunting_dog", "red_fox", "kit_fox", "Arctic_fox", "grey_fox",
    ],
    "appliance": [
        "refrigerator", "stove", "microwave", "dishwasher", "toaster",
        "Dutch_oven", "frying_pan", "wok", "rotisserie",
    ],
    "control": [
        "school_bus", "zebra", "banana", "volcano", "space_shuttle", "goldfish",
    ],
}

GROUPS = ("dog", "wild_canid", "extended_canid", "appliance", "control")
PREDICTED_GROUPS = ("dog", "canid", "other")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--eval-split", choices=("val_tune", "val_test"), default="val_tune"
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=128,
        help="Cap images loaded per split. Use 0 to load all selected rows.",
    )
    parser.add_argument("--image-chunk-size", type=int, default=128)
    parser.add_argument("--class-index", type=Path, default=None)
    return parser.parse_args()


def predicted_group(index: int, dog_indices: set[int], canid_indices: set[int]) -> str:
    """Map a predicted class index to dog / canid / other."""
    if index in dog_indices:
        return "dog"
    if index in canid_indices:
        return "canid"
    return "other"


class _ProbabilityModel:
    """Tiny adapter so unlearn.evaluate() can consume cached probabilities."""

    def __init__(self, probabilities: np.ndarray):
        self.probabilities = probabilities

    def __call__(self, images, training=False):
        return tf.constant(self.probabilities)


def summarise(
    probabilities: np.ndarray,
    labels: np.ndarray,
    rows: list[dict],
    dog_indices: set[int],
    canid_indices: set[int],
) -> dict:
    """Compute V1-V5 metrics from one model's probabilities on the eval split."""
    predicted = np.argmax(probabilities, axis=-1)
    per_class: dict[str, dict] = {}
    confusion_counts = {
        group: {"n": 0, "dog": 0, "canid": 0, "other": 0} for group in GROUPS
    }
    dog_mass_sum = {group: 0.0 for group in GROUPS}

    for position, row in enumerate(rows):
        true_index = int(row["class_index_0b"])
        name = row["name"]
        group = row["group"]
        record = per_class.setdefault(
            name,
            {
                "group": group,
                "class_index_0b": true_index,
                "n": 0,
                "correct": 0,
                "confidence_sum": 0.0,
            },
        )
        record["n"] += 1
        record["correct"] += int(predicted[position] == true_index)
        record["confidence_sum"] += float(probabilities[position, true_index])

        target = confusion_counts[group]
        target["n"] += 1
        target[predicted_group(int(predicted[position]), dog_indices, canid_indices)] += 1
        dog_mass_sum[group] += float(
            np.sum(probabilities[position, sorted(dog_indices)])
        )

    for record in per_class.values():
        record["top1"] = record["correct"] / record["n"]
        record["mean_confidence"] = record["confidence_sum"] / record["n"]
        del record["correct"], record["confidence_sum"]

    confusion = {
        group: {
            "n": counts["n"],
            **{
                key: counts[key] / counts["n"] if counts["n"] else 0.0
                for key in PREDICTED_GROUPS
            },
        }
        for group, counts in confusion_counts.items()
    }
    dog_mass = {
        group: dog_mass_sum[group] / confusion_counts[group]["n"]
        if confusion_counts[group]["n"]
        else 0.0
        for group in GROUPS
    }

    # evaluate() runs the model, so pass a stub that returns the cached probs.
    metrics = evaluate(_ProbabilityModel(probabilities), None, labels, dog_indices)
    return {
        "per_class": per_class,
        "confusion_counts": confusion_counts,
        "confusion_fractions": confusion,
        "dog_probability_mass": dog_mass,
        "dog_top1": metrics["dog_top1"],
        "dog_exact_top1": metrics["dog_exact_top1"],
        "dog_exact_top1_by_class": metrics["dog_exact_top1_by_class"],
        "wild_canid_top1": float(
            np.mean(
                [
                    predicted[i] == int(row["class_index_0b"])
                    for i, row in enumerate(rows)
                    if row["group"] == "wild_canid"
                ]
            )
        )
        if any(row["group"] == "wild_canid" for row in rows)
        else 0.0,
    }


def write_per_class_csv(path: Path, report: dict) -> None:
    """Flat per-class table for both model states (V1 and V3)."""
    fieldnames = ["model", "name", "group", "class_index_0b", "n", "top1", "mean_confidence"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for state in ("before", "after"):
            for name, record in report[state]["per_class"].items():
                writer.writerow({
                    "model": state,
                    "name": name,
                    "group": record["group"],
                    "class_index_0b": record["class_index_0b"],
                    "n": record["n"],
                    "top1": record["top1"],
                    "mean_confidence": record["mean_confidence"],
                })


def predict_probabilities(model, root: Path, rows: list[dict], max_images: int, chunk_size: int) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    selected = select_image_rows(rows, max_images)
    probs, labels = [], []
    for images, batch_labels in iter_image_batches(root, selected, 0, chunk_size):
        probs.append(model(images, training=False).numpy())
        labels.append(batch_labels)
    if not probs:
        raise ValueError("no images selected; check --manifest, --root and split names")
    return np.concatenate(probs), np.concatenate(labels), selected[: len(np.concatenate(labels))]


def _remap_group(row: dict) -> str | None:
    """Map a manifest row to a Phase 2 evaluation group.

    Supports both phase2 manifests (group already in GROUPS) and #67 manifests
    (group is dog/canid/other) by resolving the class name against #64 sets.
    Returns None for rows not in any evaluated Phase 2 group.
    """
    group = row.get("group", "")
    if group in GROUPS:
        return group
    name = row.get("name", "")
    if group == "dog" or name in {n for n in row.get("_dog_names", [])}:
        return "dog"
    for candidate, names in EXPECTED_SELECTED.items():
        if name in names:
            return candidate
    # Dog classes from #67 are group=dog but may not be in EXPECTED_SELECTED keys.
    if group == "dog":
        return "dog"
    return None


def remap_rows_for_phase2(rows: list[dict]) -> list[dict]:
    """Return rows annotated with Phase 2 groups, dropping unevaluated rows."""
    remapped = []
    for row in rows:
        group = _remap_group(row)
        if group is None:
            continue
        new_row = dict(row)
        new_row["phase2_group"] = group
        remapped.append(new_row)
    return remapped


def run(args: argparse.Namespace, original, unlearned) -> dict:
    """Evaluate both models on one split and write the report files."""
    if not args.model.is_file():
        raise FileNotFoundError(f"unlearned model not found: {args.model}")
    rows = load_rows(args.manifest)
    eval_rows = select_rows(rows, args.eval_split)
    eval_rows = remap_rows_for_phase2(eval_rows)
    # normalize group field for downstream code
    for row in eval_rows:
        row["group"] = row["phase2_group"]
    chunk_size = getattr(args, "image_chunk_size", 128)

    remapped_all = remap_rows_for_phase2(rows)
    for row in remapped_all:
        row["group"] = row["phase2_group"]

    dog_indices = {int(row["class_index_0b"]) for row in remapped_all if row["group"] == "dog"}
    canid_indices = {
        int(row["class_index_0b"])
        for row in remapped_all
        if row["group"] in ("wild_canid", "extended_canid")
    }
    if not dog_indices:
        raise ValueError("manifest must contain dog group")

    class_sets = {
        group: sorted({row["name"] for row in remapped_all if row["group"] == group})
        for group in GROUPS
    }
    all_names = {row["name"] for row in rows}
    missing_selected = {
        group: [name for name in names if name not in all_names]
        for group, names in EXPECTED_SELECTED.items()
    }
    missing_selected = {k: v for k, v in missing_selected.items() if v}

    selected_rows = select_image_rows(eval_rows, args.max_images)
    labels = np.array([int(row["class_index_0b"]) for row in selected_rows], dtype=np.int32)
    if len(labels) == 0:
        raise ValueError("no images selected; check --manifest, --root and split names")

    report = {
        "settings": {
            "manifest": str(args.manifest),
            "root": str(args.root),
            "model": str(args.model),
            "eval_split": args.eval_split,
            "max_images": args.max_images,
            "image_chunk_size": chunk_size,
            "class_index": str(args.class_index) if args.class_index else None,
            "class_sets": class_sets,
            "expected_selected": EXPECTED_SELECTED,
            "missing_selected": missing_selected,
            "dog_indices": sorted(dog_indices),
            "canid_indices": sorted(canid_indices),
            "git_sha": _git_sha(),
        },
        "n_images": len(labels),
    }
    # Evaluate original, then unlearned, chunking to avoid loading all images.
    for state, model in (("before", original), ("after", unlearned)):
        probs, _, used_rows = predict_probabilities(
            model, args.root, eval_rows, args.max_images, chunk_size
        )
        report[state] = summarise(probs, labels[: len(used_rows)], used_rows, dog_indices, canid_indices)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "phase2_metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    write_per_class_csv(args.out_dir / "phase2_per_class.csv", report)
    return report


def main() -> None:
    args = parse_args()
    report = run(args, build_model(), keras.models.load_model(args.model))
    print(
        json.dumps(
            {
                "eval_split": args.eval_split,
                "n_images": report["n_images"],
                "before": {
                    key: report["before"][key]
                    for key in ("dog_top1", "dog_exact_top1", "wild_canid_top1")
                },
                "after": {
                    key: report["after"][key]
                    for key in ("dog_top1", "dog_exact_top1", "wild_canid_top1")
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
