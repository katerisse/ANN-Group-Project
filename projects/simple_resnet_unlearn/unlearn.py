#!/usr/bin/env python3
"""Minimal ResNet50 dog unlearning demo.

Load ImageNet ResNet50, freeze the pretrained feature extractor, update only
the final classifier head with a few NegGrad steps on dog images, and report
dog/retain top-1 before and after. This script is deliberately standalone: it
reads a manifest CSV directly and imports nothing from ``src/unlearning``.

Example (once the #67 subset manifest exists):

    python projects/simple_resnet_unlearn/unlearn.py \
        --manifest /path/to/subset_manifest.csv \
        --root ~/Documents/imagenet \
        --out-dir results/simple_resnet_unlearn
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf
from keras.applications import ResNet50
from keras.applications.resnet50 import preprocess_input
from PIL import Image

IMAGE_SIZE = 224
REQUIRED_COLUMNS = ("split", "group", "relative_path", "class_index_0b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("results/simple_resnet_unlearn"))
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-images", type=int, default=32)
    parser.add_argument(
        "--eval-split",
        choices=("val_tune", "val_test"),
        default="val_tune",
        help="Split used for the before/after report. Default val_tune so "
        "val_test is reserved for one final run with frozen settings.",
    )
    return parser.parse_args()


def load_rows(manifest_path: Path) -> list[dict]:
    """Read the manifest and fail clearly if the needed columns are absent."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest_path}")
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [name for name in REQUIRED_COLUMNS if name not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{manifest_path} is missing columns: {missing}")
        return list(reader)


def select_rows(rows: list[dict], split: str, group: str | None = None) -> list[dict]:
    """Filter manifest rows by split and optional group."""
    return [
        row
        for row in rows
        if row["split"] == split and (group is None or row["group"] == group)
    ]


def load_images(
    root: Path,
    rows: list[dict],
    max_images: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a small batch of class-folder images and their ImageNet labels."""
    if not root.is_dir():
        raise FileNotFoundError(f"image root not found: {root}")
    images, labels = [], []
    for row in rows[:max_images]:
        path = root / row["relative_path"]
        if not path.is_file():
            raise FileNotFoundError(f"image not found: {path}")
        with Image.open(path) as image:
            rgb = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
            images.append(preprocess_input(np.asarray(rgb, dtype=np.float32)))
        labels.append(int(row["class_index_0b"]))
    if not images:
        raise ValueError("no images selected; check --manifest, --root and split names")
    return np.stack(images), np.asarray(labels, dtype=np.int32)


def build_model():
    """Load the pinned ImageNet ResNet50 with its original classifier head."""
    return ResNet50(weights="imagenet")


def freeze_backbone(model) -> None:
    """Freeze every layer except the final Dense(1000) head, then assert it."""
    head = model.layers[-1]
    if not isinstance(head, keras.layers.Dense) or head.units != 1000:
        raise ValueError("expected the final layer to be Dense(1000)")
    for layer in model.layers[:-1]:
        layer.trainable = False
    head.trainable = True
    assert all(not layer.trainable for layer in model.layers[:-1])
    assert head.trainable


def dog_loss(model, images: np.ndarray, labels: np.ndarray) -> float:
    """Mean cross-entropy on dog images (higher means less dog recognition)."""
    logits = model(images, training=False)
    loss = keras.losses.sparse_categorical_crossentropy(labels, logits, from_logits=True)
    return float(tf.reduce_mean(loss).numpy())


def neggrad_step(model, images: np.ndarray, labels: np.ndarray, optimizer) -> float:
    """One gradient-ascent step on dog loss, updating only the head weights."""
    head = model.layers[-1]
    with tf.GradientTape() as tape:
        logits = model(images, training=False)
        per_example = keras.losses.sparse_categorical_crossentropy(
            labels, logits, from_logits=True
        )
        objective = -tf.reduce_mean(per_example)  # ascent == minimise the negative
    gradients = tape.gradient(objective, head.trainable_variables)
    optimizer.apply_gradients(zip(gradients, head.trainable_variables))
    return float(tf.reduce_mean(per_example).numpy())


def evaluate(
    model,
    images: np.ndarray,
    labels: np.ndarray,
    dog_indices: set[int],
) -> dict[str, float]:
    """Report dog top-1, exact dog accuracy, and retain top-1.

    ``dog_top1`` counts any subset dog class as correct, so it stays high when
    the frozen backbone still separates dogs from non-dogs. ``dog_exact_top1``
    requires the original breed and is the metric that shows head-level change.
    ``dog_exact_top1_by_class`` breaks that down by ImageNet class index.
    """
    predicted = np.argmax(model(images, training=False).numpy(), axis=-1)
    dog = np.isin(labels, list(dog_indices))
    per_breed = {
        str(index): float(np.mean(predicted[labels == index] == index))
        for index in sorted(dog_indices)
        if (labels == index).any()
    }
    return {
        "dog_top1": float(np.mean(np.isin(predicted[dog], list(dog_indices))))
        if dog.any()
        else 0.0,
        "dog_exact_top1": float(np.mean(predicted[dog] == labels[dog]))
        if dog.any()
        else 0.0,
        "dog_exact_top1_by_class": per_breed,
        "retain_top1": float(np.mean(predicted[~dog] == labels[~dog]))
        if (~dog).any()
        else 0.0,
    }


def head_weight_snapshot(model) -> list[np.ndarray]:
    """Copy the head's trainable weights so we can prove they changed."""
    return [variable.numpy().copy() for variable in model.layers[-1].trainable_variables]


def head_weight_delta_l2(original: list[np.ndarray], model) -> float:
    """L2 norm of the head-weight change since ``original`` was captured."""
    current = [variable.numpy() for variable in model.layers[-1].trainable_variables]
    squared = sum(float(np.sum((after - before) ** 2)) for before, after in zip(original, current))
    return float(np.sqrt(squared))


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(args: argparse.Namespace, model) -> dict:
    """Run the whole demo with an injected model, returning the report dict."""
    keras.utils.set_random_seed(args.seed)
    rows = load_rows(args.manifest)
    dog_indices = {
        int(row["class_index_0b"]) for row in rows if row["group"] == "dog"
    }
    if not dog_indices:
        raise ValueError("manifest contains no rows with group='dog'")

    train_rows = select_rows(rows, "train_forget", "dog")
    eval_rows = select_rows(rows, args.eval_split)
    dog_images, dog_labels = load_images(args.root, train_rows, args.max_images)
    eval_images, eval_labels = load_images(args.root, eval_rows, args.max_images)

    freeze_backbone(model)
    original_head = head_weight_snapshot(model)
    report = {
        "settings": {
            "manifest": str(args.manifest),
            "root": str(args.root),
            "eval_split": args.eval_split,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "seed": args.seed,
            "max_images": args.max_images,
            "dog_indices": sorted(dog_indices),
        },
        "git_sha": _git_sha(),
        "before": evaluate(model, eval_images, eval_labels, dog_indices),
    }

    optimizer = keras.optimizers.SGD(learning_rate=args.lr)
    dog_losses = []
    for step in range(args.steps):
        start = (step * args.batch_size) % len(dog_labels)
        batch = slice(start, start + args.batch_size)
        dog_losses.append(
            neggrad_step(
                model,
                dog_images[batch],
                dog_labels[batch],
                optimizer,
            )
        )

    report["after"] = evaluate(model, eval_images, eval_labels, dog_indices)
    report["dog_loss_per_step"] = dog_losses
    report["head_weight_delta_l2"] = head_weight_delta_l2(original_head, model)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save(args.out_dir / "unlearned_resnet50.keras")
    (args.out_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    args = parse_args()
    report = run(args, build_model())
    print(json.dumps({"before": report["before"], "after": report["after"]}, indent=2))


if __name__ == "__main__":
    main()
