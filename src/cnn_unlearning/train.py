"""Shared training loop for the from-scratch CNN unlearning arms."""

from __future__ import annotations

import csv
import json
import math
import random
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import tensorflow as tf

from cnn_unlearning.data import resize_to_64
from cnn_unlearning.model import build_model
from cnn_unlearning.seeding import set_seed
from unlearning.data.preprocess import ResNet50Preprocessor
from unlearning.data.tfdata import build_train_dataset
from unlearning.splits import FIELDS, ManifestRow, Split, load_manifest

ROOT = Path(__file__).resolve().parents[2]
CLASSES_PATH = ROOT / "manifests" / "cnn_unlearning" / "subset_classes.json"
CLASS_INDEX_PATH = ROOT / "manifests" / "cnn_unlearning" / "subset_class_index.json"


def _load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def _select_rows(rows: list[ManifestRow], exclude_group: str) -> list[ManifestRow]:
    retain = [row for row in rows if row.split == Split.TRAIN_RETAIN.value]
    if exclude_group == "none":
        forget = [row for row in rows if row.split == Split.TRAIN_FORGET.value]
        selected = forget + retain
    elif exclude_group == "dog":
        if any(row.group == "dog" for row in retain):
            raise ValueError("dog row found in train_retain; cannot build reference")
        selected = retain
    else:
        raise ValueError(f"unsupported exclude_group: {exclude_group}")
    if not selected:
        raise ValueError("no training rows selected from subset manifest")
    return selected


def _label_lookup(class_index: dict[str, int]) -> tf.Tensor:
    original_indices = [int(key) for key in class_index]
    lookup = [-1] * (max(original_indices) + 1)
    for key, rank in class_index.items():
        lookup[int(key)] = int(rank)
    return tf.constant(lookup, dtype=tf.int32)


def _build_dataset(
    rows: list[ManifestRow],
    root: Path,
    split: str,
    config: dict,
    seed: int,
    lookup: tf.Tensor,
) -> tf.data.Dataset:
    """Build one arm through the hook from an already shuffled row list."""
    with TemporaryDirectory() as temp_dir:
        manifest = Path(temp_dir) / "shuffled_subset_manifest.csv"
        with manifest.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            # The hook loads one split per call; retagging the temp copy does
            # not change which images or labels are used.
            writer.writerows(asdict(replace(row, split=split)) for row in rows)
        dataset = build_train_dataset(
            manifest_path=manifest,
            root=root,
            split=split,
            purpose="train",
            preprocessor=ResNet50Preprocessor(),
            batch_size=config["batch_size"],
            shuffle=False,
            seed=seed,
        )

    dataset = dataset.map(
        lambda images, labels: (images, tf.gather(lookup, labels)),
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=True,
    )
    dataset = resize_to_64(dataset)
    # Small seeded buffer only reshuffles batches between epochs; image order
    # comes from the Python-shuffled rows above.
    return dataset.shuffle(
        buffer_size=config["batch_size"],
        seed=seed,
        reshuffle_each_iteration=True,
    ).repeat()


def run_training(
    exclude_group: str,
    seed: int,
    config_path: str | Path,
    root: str | Path,
    manifest_path: str | Path,
) -> dict:
    """Train one retraining-from-scratch arm and save its final-step artifacts."""
    config = _load_json(Path(config_path).expanduser())
    dataset_root = Path(root).expanduser()
    subset_manifest = Path(manifest_path).expanduser()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"dataset root is not a directory: {dataset_root}")
    if not subset_manifest.is_file():
        raise FileNotFoundError(f"subset manifest not found: {subset_manifest}")
    if config["optimizer"] != "adam":
        raise ValueError(f"unsupported optimizer: {config['optimizer']}")

    classes = _load_json(CLASSES_PATH)
    class_index = _load_json(CLASS_INDEX_PATH)
    rows = _select_rows(load_manifest(subset_manifest), exclude_group)
    random.Random(seed).shuffle(rows)
    missing = {row.class_index_0b for row in rows} - {int(k) for k in class_index}
    if missing:
        raise ValueError(f"rows outside the subset class index: {sorted(missing)}")

    set_seed(seed)
    model = build_model(class_index_path=CLASS_INDEX_PATH, image_size=config["image_size"])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config["learning_rate"]),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )

    split = (
        Split.TRAIN_FORGET.value if exclude_group == "none" else Split.TRAIN_RETAIN.value
    )
    dataset = _build_dataset(rows, dataset_root, split, config, seed, _label_lookup(class_index))

    steps = config["step_budget"]
    if steps <= 500:
        steps_per_epoch = steps
        epochs = 1
    else:
        if steps % 500 != 0:
            raise ValueError(
                f"step_budget {steps} must be divisible by 500 when over 500"
            )
        steps_per_epoch = 500
        epochs = steps // 500

    started = time.perf_counter()
    history = model.fit(
        dataset,
        steps_per_epoch=steps_per_epoch,
        epochs=epochs,
        verbose=0,
    )
    elapsed = time.perf_counter() - started

    arm = "baseline" if exclude_group == "none" else "reference"
    output_dir = ROOT / "models" / "cnn_unlearning" / f"{arm}_seed{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(output_dir / "model.keras")
    (output_dir / "history.json").write_text(
        json.dumps({"epoch": history.epoch, "history": history.history}, indent=2) + "\n"
    )

    metadata = {
        "arm": arm,
        "exclude_group": exclude_group,
        "training_seed": seed,
        "subset_seed": classes["seed"],
        "classes": classes["classes"],
        "image_count": len(rows),
        "class_count": len({row.class_index_0b for row in rows}),
        "config": config,
        "device": "GPU" if tf.config.list_logical_devices("GPU") else "CPU",
        "steps": steps,
        "keras_epochs": len(history.epoch),
        # Both arms use the same step budget, so the reference (fewer images)
        # makes more passes over its data than the baseline.
        "data_passes": steps * config["batch_size"] / len(rows),
        "steps_per_pass": math.ceil(len(rows) / config["batch_size"]),
        "wall_seconds": elapsed,
        "tensorflow_version": tf.__version__,
        "git_sha": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata
