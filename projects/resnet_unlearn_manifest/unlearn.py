#!/usr/bin/env python3
"""Minimal ResNet50 dog unlearning demo.

Load ImageNet ResNet50 and run either head-only NegGrad (default) or
full-backbone GradDiff unlearning on dog images, then report before/after
dog/retain metrics. This script is deliberately standalone: it reads a manifest
CSV directly and imports nothing from ``src/unlearning``.

Example:

    python projects/resnet_unlearn_manifest/unlearn.py \
        --manifest /path/to/subset_manifest.csv \
        --root ~/Documents/imagenet \
        --out-dir results/simple_resnet_unlearn \
        --trainable head   # or all for full-backbone GradDiff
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
    parser.add_argument(
        "--max-images",
        type=int,
        default=32,
        help="Cap images loaded per split. Use 0 to load all selected rows.",
    )
    parser.add_argument(
        "--image-chunk-size",
        type=int,
        default=128,
        help="Images per inference chunk when evaluating large splits.",
    )
    parser.add_argument(
        "--eval-split",
        choices=("val_tune", "val_test"),
        default="val_tune",
        help="Split used for the before/after report. Default val_tune so "
        "val_test is reserved for one final run with frozen settings.",
    )
    parser.add_argument(
        "--trainable",
        choices=("head", "all"),
        default="head",
        help="Which weights to update: head-only (default) or all layers for "
        "full-backbone unlearning.",
    )
    parser.add_argument(
        "--lambda-retain",
        type=float,
        default=1.0,
        help="Weight for retain loss in full-backbone GradDiff. Ignored for head-only.",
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


def select_image_rows(rows: list[dict], max_images: int) -> list[dict]:
    """Return the selected rows; max_images <= 0 means all rows."""
    if max_images <= 0:
        return list(rows)
    return rows[:max_images]


def load_images(
    root: Path,
    rows: list[dict],
    max_images: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load class-folder images and their ImageNet labels."""
    if not root.is_dir():
        raise FileNotFoundError(f"image root not found: {root}")
    selected = select_image_rows(rows, max_images)
    images, labels = [], []
    for row in selected:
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


def iter_image_batches(
    root: Path,
    rows: list[dict],
    max_images: int,
    chunk_size: int,
):
    """Yield (images, labels) chunks without stacking all images in memory."""
    selected = select_image_rows(rows, max_images)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    for start in range(0, len(selected), chunk_size):
        yield load_images(root, selected[start:start + chunk_size], 0)


def build_model():
    """Load the pinned ImageNet ResNet50 with its original classifier head."""
    return ResNet50(weights="imagenet")


def freeze_backbone(model) -> None:
    """Freeze every layer except the final Dense(1000) head, then assert it."""
    configure_trainable(model, "head")


def configure_trainable(model, mode: str = "head") -> None:
    """Set which model weights are trainable.

    mode="head": freeze everything except the final Dense(1000) head.
    mode="all":  unfreeze all layers for full-backbone unlearning.
    """
    head = model.layers[-1]
    if not isinstance(head, keras.layers.Dense) or head.units != 1000:
        raise ValueError("expected the final layer to be Dense(1000)")
    if mode == "head":
        for layer in model.layers[:-1]:
            layer.trainable = False
        head.trainable = True
        assert all(not layer.trainable for layer in model.layers[:-1])
        assert head.trainable
    elif mode == "all":
        for layer in model.layers:
            layer.trainable = True
        assert all(layer.trainable for layer in model.layers)
    else:
        raise ValueError(f"unknown trainable mode: {mode}")


def dog_loss(model, images: np.ndarray, labels: np.ndarray) -> float:
    """Mean cross-entropy on dog images (higher means less dog recognition)."""
    logits = model(images, training=False)
    loss = keras.losses.sparse_categorical_crossentropy(labels, logits, from_logits=True)
    return float(tf.reduce_mean(loss).numpy())


def neggrad_step(
    model,
    images: np.ndarray,
    labels: np.ndarray,
    optimizer,
    trainable_vars=None,
    training: bool = False,
) -> float:
    """One gradient-ascent step on dog loss.

    By default updates only the final head (legacy head-only behavior). Pass
    trainable_vars=model.trainable_variables and training=True for full-backbone.
    """
    if trainable_vars is None:
        trainable_vars = model.layers[-1].trainable_variables
    with tf.GradientTape() as tape:
        logits = model(images, training=training)
        per_example = keras.losses.sparse_categorical_crossentropy(
            labels, logits, from_logits=True
        )
        objective = -tf.reduce_mean(per_example)  # ascent == minimise the negative
    gradients = tape.gradient(objective, trainable_vars)
    optimizer.apply_gradients(zip(gradients, trainable_vars))
    return float(tf.reduce_mean(per_example).numpy())


def graddiff_step(
    model,
    forget_images: np.ndarray,
    forget_labels: np.ndarray,
    retain_images: np.ndarray,
    retain_labels: np.ndarray,
    optimizer,
    lambda_retain: float = 1.0,
    trainable_vars=None,
    training: bool = True,
) -> dict[str, float]:
    """One GradDiff step: ascend forget loss, descend retain loss.

    loss = -forget_ce + lambda_retain * retain_ce
    """
    if trainable_vars is None:
        trainable_vars = list(model.trainable_variables)
    with tf.GradientTape() as tape:
        forget_logits = model(forget_images, training=training)
        forget_ce = tf.reduce_mean(
            keras.losses.sparse_categorical_crossentropy(
                forget_labels, forget_logits, from_logits=True
            )
        )
        retain_logits = model(retain_images, training=training)
        retain_ce = tf.reduce_mean(
            keras.losses.sparse_categorical_crossentropy(
                retain_labels, retain_logits, from_logits=True
            )
        )
        objective = -forget_ce + lambda_retain * retain_ce
    gradients = tape.gradient(objective, trainable_vars)
    optimizer.apply_gradients(zip(gradients, trainable_vars))
    return {
        "forget_ce": float(forget_ce.numpy()),
        "retain_ce": float(retain_ce.numpy()),
        "objective": float(objective.numpy()),
    }


def predict_labels(model, images: np.ndarray, chunk_size: int = 128) -> np.ndarray:
    """Predict class indices, chunking inference to limit memory spikes."""
    if images is None:
        raise ValueError("images must not be None")
    if chunk_size <= 0 or len(images) <= chunk_size:
        return np.argmax(model(images, training=False).numpy(), axis=-1)
    parts = []
    for start in range(0, len(images), chunk_size):
        batch = images[start:start + chunk_size]
        parts.append(np.argmax(model(batch, training=False).numpy(), axis=-1))
    return np.concatenate(parts)


def evaluate(
    model,
    images: np.ndarray | None,
    labels: np.ndarray,
    dog_indices: set[int],
    chunk_size: int = 128,
) -> dict[str, float]:
    """Report dog top-1, exact dog accuracy, and retain top-1.

    ``dog_top1`` counts any subset dog class as correct, so it stays high when
    the frozen backbone still separates dogs from non-dogs. ``dog_exact_top1``
    requires the original breed and is the metric that shows head-level change.
    ``dog_exact_top1_by_class`` breaks that down by ImageNet class index.
    """
    if images is None:
        predicted = np.argmax(model(None, training=False).numpy(), axis=-1)
    else:
        predicted = predict_labels(model, images, chunk_size=chunk_size)
    return _metrics_from_predictions(predicted, labels, dog_indices)


def evaluate_rows(
    model,
    root: Path,
    rows: list[dict],
    dog_indices: set[int],
    max_images: int,
    chunk_size: int = 128,
) -> dict[str, float]:
    """Evaluate by loading/predicting one chunk at a time."""
    selected = select_image_rows(rows, max_images)
    labels = np.array([int(row["class_index_0b"]) for row in selected], dtype=np.int32)
    if len(labels) == 0:
        raise ValueError("no images selected; check --manifest, --root and split names")
    predicted_parts = []
    for images, _ in iter_image_batches(root, selected, 0, chunk_size):
        predicted_parts.append(predict_labels(model, images, chunk_size=len(images)))
    predicted = np.concatenate(predicted_parts)
    return _metrics_from_predictions(predicted, labels, dog_indices)


def _metrics_from_predictions(
    predicted: np.ndarray, labels: np.ndarray, dog_indices: set[int]
) -> dict[str, float]:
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


def weight_snapshot(variables) -> list[np.ndarray]:
    """Copy trainable variables so weight deltas can be reported."""
    return [v.numpy().copy() for v in variables]


def weight_delta_l2(original: list[np.ndarray], variables) -> float:
    """L2 norm of weight change since ``original`` was captured."""
    current = [v.numpy() for v in variables]
    squared = sum(float(np.sum((a - b) ** 2)) for b, a in zip(original, current))
    return float(np.sqrt(squared))


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _sample_batch(rows: list[dict], batch_size: int, rng: np.random.Generator) -> list[dict]:
    """Sample a batch with replacement so small splits still work."""
    if not rows:
        raise ValueError("cannot sample from empty rows")
    idx = rng.integers(0, len(rows), size=batch_size)
    return [rows[int(i)] for i in idx]


def run(args: argparse.Namespace, model) -> dict:
    """Run the whole demo with an injected model, returning the report dict."""
    keras.utils.set_random_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    rows = load_rows(args.manifest)
    dog_indices = {
        int(row["class_index_0b"]) for row in rows if row["group"] == "dog"
    }
    if not dog_indices:
        raise ValueError("manifest contains no rows with group='dog'")

    trainable = getattr(args, "trainable", "head")
    lambda_retain = float(getattr(args, "lambda_retain", 1.0))
    train_rows = select_image_rows(select_rows(rows, "train_forget", "dog"), args.max_images)
    retain_rows = select_image_rows(select_rows(rows, "train_retain"), args.max_images)
    eval_rows = select_image_rows(select_rows(rows, args.eval_split), args.max_images)
    if not train_rows:
        raise ValueError("no train_forget dog rows selected")
    if trainable == "all" and not retain_rows:
        raise ValueError("no train_retain rows selected for full-backbone unlearning")
    chunk_size = getattr(args, "image_chunk_size", 128)

    configure_trainable(model, trainable)
    original_head = head_weight_snapshot(model)
    backbone_vars = [v for layer in model.layers[:-1] for v in layer.trainable_variables]
    # Snapshot backbone vars in their original trainable state? For head mode they
    # are not trainable, but we still want to report whether they changed (they
    # shouldn't). Capture all backbone variables regardless of trainable flag.
    all_backbone_vars = [v for layer in model.layers[:-1] for v in layer.variables]
    original_backbone = weight_snapshot(all_backbone_vars)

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
            "image_chunk_size": chunk_size,
            "trainable": trainable,
            "lambda_retain": lambda_retain,
            "dog_indices": sorted(dog_indices),
        },
        "git_sha": _git_sha(),
        "before": evaluate_rows(model, args.root, eval_rows, dog_indices, 0, chunk_size),
    }

    optimizer = keras.optimizers.SGD(learning_rate=args.lr)
    dog_losses = []
    retain_losses = []
    objectives = []
    for step in range(args.steps):
        if trainable == "head":
            start = (step * args.batch_size) % len(train_rows)
            batch_rows = train_rows[start:start + args.batch_size]
            if len(batch_rows) < args.batch_size:
                batch_rows = batch_rows + train_rows[: args.batch_size - len(batch_rows)]
            dog_images, dog_labels = load_images(args.root, batch_rows, 0)
            dog_losses.append(neggrad_step(model, dog_images, dog_labels, optimizer))
        else:
            forget_batch = _sample_batch(train_rows, args.batch_size, rng)
            retain_batch = _sample_batch(retain_rows, args.batch_size, rng)
            dog_images, dog_labels = load_images(args.root, forget_batch, 0)
            retain_images, retain_labels = load_images(args.root, retain_batch, 0)
            step_metrics = graddiff_step(
                model,
                dog_images,
                dog_labels,
                retain_images,
                retain_labels,
                optimizer,
                lambda_retain=lambda_retain,
                trainable_vars=list(model.trainable_variables),
                training=True,
            )
            dog_losses.append(step_metrics["forget_ce"])
            retain_losses.append(step_metrics["retain_ce"])
            objectives.append(step_metrics["objective"])

    report["after"] = evaluate_rows(model, args.root, eval_rows, dog_indices, 0, chunk_size)
    report["dog_loss_per_step"] = dog_losses
    if trainable == "all":
        report["retain_loss_per_step"] = retain_losses
        report["objective_per_step"] = objectives
    report["head_weight_delta_l2"] = head_weight_delta_l2(original_head, model)
    report["backbone_weight_delta_l2"] = weight_delta_l2(original_backbone, all_backbone_vars)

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
