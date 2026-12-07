import argparse
import csv
import json
import sys
from pathlib import Path

import keras
import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import unlearn  # noqa: E402

FIELDS = ["split", "group", "relative_path", "class_index_0b", "synset", "name"]


def _write_manifest(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "imagenet"
    root.mkdir()
    rows = []
    for folder, index, group, split, count in (
        ("Chihuahua", 151, "dog", "train_forget", 4),
        ("Chihuahua", 151, "dog", "val_test", 2),
        ("tench", 0, "other", "train_retain", 4),
        ("tench", 0, "other", "val_test", 2),
    ):
        directory = root / folder
        directory.mkdir(exist_ok=True)
        for number in range(count):
            name = f"{folder}_{number}.jpg"
            Image.new("RGB", (16, 16), color=(number * 40, 100, 100)).save(
                directory / name
            )
            rows.append(
                {
                    "split": split,
                    "group": group,
                    "relative_path": f"{folder}/{name}",
                    "class_index_0b": index,
                    "synset": "n00000000",
                    "name": folder,
                }
            )
    manifest = tmp_path / "subset_manifest.csv"
    _write_manifest(manifest, rows)
    return manifest, root


def _model():
    return keras.Sequential(
        [
            keras.Input((unlearn.IMAGE_SIZE, unlearn.IMAGE_SIZE, 3)),
            keras.layers.GlobalAveragePooling2D(),
            keras.layers.Dense(1000),
        ]
    )


def test_load_rows_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("split,group\nval_test,dog\n")

    with pytest.raises(ValueError, match="missing columns"):
        unlearn.load_rows(path)


def test_select_rows_filters_split_and_group(tmp_path):
    manifest, _ = _fixture(tmp_path)
    rows = unlearn.load_rows(manifest)

    forget = unlearn.select_rows(rows, "train_forget", "dog")
    test_dogs = unlearn.select_rows(rows, "val_test", "dog")

    assert len(forget) == 4
    assert len(test_dogs) == 2
    assert all(row["group"] == "dog" for row in forget + test_dogs)


def test_load_images_reads_jpegs_and_labels(tmp_path):
    manifest, root = _fixture(tmp_path)
    rows = unlearn.select_rows(unlearn.load_rows(manifest), "val_test")
    images, labels = unlearn.load_images(root, rows, max_images=4)

    assert images.shape == (4, unlearn.IMAGE_SIZE, unlearn.IMAGE_SIZE, 3)
    assert labels.tolist() == [151, 151, 0, 0]


def test_freeze_backbone_leaves_only_the_head_trainable():
    model = _model()
    unlearn.freeze_backbone(model)

    assert [layer.trainable for layer in model.layers] == [False, True]


class _StubModel:
    """Returns fixed logits so metric math can be checked exactly."""

    def __init__(self, logits):
        self.logits = tf.constant(logits, dtype=tf.float32)

    def __call__(self, images, training=False):
        return self.logits


def test_evaluate_separates_any_dog_from_exact_dog_accuracy():
    logits = np.full((4, 1000), -10.0, dtype=np.float32)
    logits[0, 151] = 5.0  # breed 151 correct
    logits[1, 151] = 5.0  # breed 152 predicted as another dog breed
    logits[2, 0] = 5.0  # retain correct
    logits[3, 151] = 5.0  # retain wrongly as dog
    labels = np.array([151, 152, 0, 0])

    metrics = unlearn.evaluate(_StubModel(logits), None, labels, {151, 152})

    assert metrics["dog_top1"] == 1.0
    assert metrics["dog_exact_top1"] == 0.5
    assert metrics["dog_exact_top1_by_class"] == {"151": 1.0, "152": 0.0}
    assert metrics["retain_top1"] == 0.5


def test_neggrad_step_increases_dog_loss():
    keras.utils.set_random_seed(1)
    model = _model()
    unlearn.freeze_backbone(model)
    images = np.random.default_rng(2).normal(size=(4, 224, 224, 3)).astype(np.float32)
    labels = np.array([151, 151, 151, 151])
    before = unlearn.dog_loss(model, images, labels)
    optimizer = keras.optimizers.SGD(learning_rate=0.5)

    step_loss = unlearn.neggrad_step(model, images, labels, optimizer)
    after = unlearn.dog_loss(model, images, labels)  # recompute after the update

    assert step_loss == pytest.approx(before)
    assert after > before


def test_run_writes_model_and_metrics(tmp_path):
    manifest, root = _fixture(tmp_path)
    args = argparse.Namespace(
        manifest=manifest,
        root=root,
        out_dir=tmp_path / "out",
        eval_split="val_test",
        steps=2,
        batch_size=2,
        lr=0.1,
        seed=3,
        max_images=4,
    )

    report = unlearn.run(args, _model())

    assert (args.out_dir / "unlearned_resnet50.keras").is_file()
    assert (args.out_dir / "metrics.json").is_file()
    saved = json.loads((args.out_dir / "metrics.json").read_text())
    assert saved == report
    assert saved["settings"]["dog_indices"] == [151]
    assert saved["settings"]["eval_split"] == "val_test"
    assert set(saved["before"]) == {
        "dog_top1",
        "dog_exact_top1",
        "dog_exact_top1_by_class",
        "retain_top1",
    }
    assert len(saved["dog_loss_per_step"]) == 2
    assert saved["head_weight_delta_l2"] > 0.0


def test_head_weight_delta_l2_is_zero_without_change():
    model = _model()
    unlearn.freeze_backbone(model)
    original = unlearn.head_weight_snapshot(model)

    assert unlearn.head_weight_delta_l2(original, model) == 0.0


def test_head_weight_delta_l2_grows_after_neggrad():
    keras.utils.set_random_seed(5)
    model = _model()
    unlearn.freeze_backbone(model)
    original = unlearn.head_weight_snapshot(model)
    images = np.random.default_rng(6).normal(size=(2, 224, 224, 3)).astype(np.float32)
    labels = np.array([151, 151])

    unlearn.neggrad_step(model, images, labels, keras.optimizers.SGD(learning_rate=0.5))

    assert unlearn.head_weight_delta_l2(original, model) > 0.0


def test_select_image_rows_zero_means_all():
    rows = [{"id": i} for i in range(5)]
    assert unlearn.select_image_rows(rows, 0) == rows
    assert unlearn.select_image_rows(rows, -1) == rows
    assert unlearn.select_image_rows(rows, 2) == rows[:2]


def test_evaluate_chunked_matches_unchunked():
    logits = np.full((4, 1000), -10.0, dtype=np.float32)
    logits[0, 151] = 5.0
    logits[1, 152] = 5.0
    logits[2, 0] = 5.0
    logits[3, 1] = 5.0
    labels = np.array([151, 151, 0, 0])

    class BatchModel:
        def __call__(self, batch, training=False):
            # Treat the batch itself as logits for this synthetic test.
            return tf.constant(batch)

    model = BatchModel()
    expected = unlearn.evaluate(model, logits, labels, {151, 152})
    chunked = unlearn.evaluate(model, logits, labels, {151, 152}, chunk_size=2)

    assert chunked == expected


def test_evaluate_rows_matches_evaluate(tmp_path):
    manifest, root = _fixture(tmp_path)
    rows = unlearn.load_rows(manifest)
    eval_rows = unlearn.select_rows(rows, "val_test")
    images, labels = unlearn.load_images(root, eval_rows, 0)

    class IdentityModel:
        """Predict the class encoded in the first pixel value of each image."""

        def __call__(self, batch, training=False):
            batch = np.asarray(batch)
            out = np.full((len(batch), 1000), -10.0, dtype=np.float32)
            for i in range(len(batch)):
                # Images are small synthetic fixtures; recover the label by argmax
                # over a known mapping: we just use the actual labels by order.
                out[i, 0] = 5.0
            return tf.constant(out)

    # Use a model that predicts the exact label by looking it up from the image
    # content: easier to compare via a deterministic model returning true labels.
    class TrueLabelModel:
        def __init__(self, all_images, all_labels):
            self.lookup = {
                images[i].tobytes(): int(all_labels[i]) for i in range(len(all_labels))
            }

        def __call__(self, batch, training=False):
            batch = np.asarray(batch)
            out = np.full((len(batch), 1000), -10.0, dtype=np.float32)
            for i in range(len(batch)):
                label = self.lookup.get(batch[i].tobytes(), 0)
                out[i, label] = 5.0
            return tf.constant(out)

    model = TrueLabelModel(images, labels)
    direct = unlearn.evaluate(model, images, labels, {151})
    by_rows = unlearn.evaluate_rows(model, root, eval_rows, {151}, 0, chunk_size=2)
    assert direct == by_rows


def test_configure_trainable_all_unfreezes_every_layer():
    model = _model()
    unlearn.configure_trainable(model, "all")
    assert all(layer.trainable for layer in model.layers)


def test_configure_trainable_head_freezes_backbone():
    model = _model()
    unlearn.configure_trainable(model, "all")
    unlearn.configure_trainable(model, "head")
    assert [layer.trainable for layer in model.layers] == [False, True]


def test_graddiff_step_returns_losses_and_updates_all_weights():
    keras.utils.set_random_seed(7)
    model = keras.Sequential(
        [
            keras.Input((unlearn.IMAGE_SIZE, unlearn.IMAGE_SIZE, 3)),
            keras.layers.Conv2D(2, 3, padding="same"),
            keras.layers.GlobalAveragePooling2D(),
            keras.layers.Dense(1000),
        ]
    )
    unlearn.configure_trainable(model, "all")
    head_before = unlearn.head_weight_snapshot(model)
    backbone_vars = [v for layer in model.layers[:-1] for v in layer.variables]
    backbone_before = unlearn.weight_snapshot(backbone_vars)
    images = np.random.default_rng(8).normal(size=(2, 224, 224, 3)).astype(np.float32)
    forget_labels = np.array([151, 151])
    retain_labels = np.array([0, 1])
    optimizer = keras.optimizers.SGD(learning_rate=0.1)

    metrics = unlearn.graddiff_step(
        model, images, forget_labels, images, retain_labels, optimizer, lambda_retain=1.0
    )

    assert set(metrics) == {"forget_ce", "retain_ce", "objective"}
    assert metrics["objective"] == pytest.approx(-metrics["forget_ce"] + metrics["retain_ce"])
    assert unlearn.head_weight_delta_l2(head_before, model) > 0.0
    assert unlearn.weight_delta_l2(backbone_before, backbone_vars) > 0.0


def test_run_all_mode_writes_retain_losses_and_backbone_delta(tmp_path):
    manifest, root = _fixture(tmp_path)
    args = argparse.Namespace(
        manifest=manifest,
        root=root,
        out_dir=tmp_path / "out_all",
        eval_split="val_test",
        steps=2,
        batch_size=2,
        lr=0.1,
        seed=3,
        max_images=4,
        image_chunk_size=2,
        trainable="all",
        lambda_retain=1.0,
    )

    model = keras.Sequential(
        [
            keras.Input((unlearn.IMAGE_SIZE, unlearn.IMAGE_SIZE, 3)),
            keras.layers.Conv2D(2, 3, padding="same"),
            keras.layers.GlobalAveragePooling2D(),
            keras.layers.Dense(1000),
        ]
    )
    report = unlearn.run(args, model)

    assert report["settings"]["trainable"] == "all"
    assert report["settings"]["lambda_retain"] == 1.0
    assert len(report["dog_loss_per_step"]) == 2
    assert len(report["retain_loss_per_step"]) == 2
    assert len(report["objective_per_step"]) == 2
    assert report["head_weight_delta_l2"] > 0.0
    assert report["backbone_weight_delta_l2"] > 0.0
    assert (args.out_dir / "metrics.json").is_file()


def test_run_head_mode_reports_zero_backbone_delta(tmp_path):
    manifest, root = _fixture(tmp_path)
    args = argparse.Namespace(
        manifest=manifest,
        root=root,
        out_dir=tmp_path / "out_head",
        eval_split="val_test",
        steps=1,
        batch_size=2,
        lr=0.1,
        seed=3,
        max_images=4,
        image_chunk_size=2,
        trainable="head",
        lambda_retain=1.0,
    )

    report = unlearn.run(args, _model())

    assert report["settings"]["trainable"] == "head"
    assert report["backbone_weight_delta_l2"] == pytest.approx(0.0)
    assert "retain_loss_per_step" not in report
