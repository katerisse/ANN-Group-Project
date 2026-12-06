"""Smoke test for the shared CNN training path on synthetic images."""

import csv
import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import tensorflow as tf

from unlearning.splits import FIELDS

REPO = Path(__file__).resolve().parents[2]
CLASSES = REPO / "manifests" / "cnn_unlearning" / "subset_classes.json"
SCRIPTS = REPO / "scripts" / "cnn_unlearning"
SEED = 7


def write_manifest(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def run_wrapper(script: str, manifest: Path, root: Path, config: Path, monkeypatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SCRIPTS / script),
            "--seed", str(SEED),
            "--root", str(root),
            "--manifest", str(manifest),
            "--config", str(config),
        ],
    )
    runpy.run_path(str(SCRIPTS / script), run_name="__main__")


def test_cnn_train_smoke(tmp_path: Path, monkeypatch) -> None:
    classes = json.loads(CLASSES.read_text())["classes"]
    dog = next(entry for entry in classes if entry["group"] == "dog")
    canid = next(entry for entry in classes if entry["group"] == "canid")
    config = json.loads((REPO / "configs" / "cnn_unlearning" / "base.json").read_text())
    config.update(batch_size=2, step_budget=4)
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(config))

    jpeg = tf.io.encode_jpeg(tf.zeros((16, 16, 3), tf.uint8)).numpy()
    root = tmp_path / "images"
    rows = []
    for entry, split in ((dog, "train_forget"), (canid, "train_retain")):
        index = entry["imagenet_index"]
        (root / str(index)).mkdir(parents=True)
        for number in range(3):
            (root / str(index) / f"{number}.jpg").write_bytes(jpeg)
            rows.append({
                "split": split,
                "source_split": "train",
                "relative_path": f"{index}/{number}.jpg",
                "class_index_1b": index + 1,
                "class_index_0b": index,
                "synset": f"n{index:08d}",
                "name": entry["name"],
                "group": entry["group"],
            })
    manifest = tmp_path / "subset_manifest.csv"
    write_manifest(manifest, rows)

    (tmp_path / ".git").symlink_to(REPO / ".git", target_is_directory=True)
    from cnn_unlearning import train

    monkeypatch.setattr(train, "ROOT", tmp_path)
    for script, arm in (
        ("train_baseline.py", "baseline"),
        ("train_reference.py", "reference"),
    ):
        run_wrapper(script, manifest, root, cfg, monkeypatch)
        out = tmp_path / "models" / "cnn_unlearning" / f"{arm}_seed{SEED}"
        assert all(
            (out / name).is_file()
            for name in ("model.keras", "history.json", "metadata.json")
        )
        history = json.loads((out / "history.json").read_text())
        assert set(history["history"]) == {"loss", "accuracy"}

    base = json.loads(
        (tmp_path / "models" / "cnn_unlearning" / f"baseline_seed{SEED}" / "metadata.json").read_text()
    )
    ref = json.loads(
        (tmp_path / "models" / "cnn_unlearning" / f"reference_seed{SEED}" / "metadata.json").read_text()
    )
    assert (base["image_count"], base["class_count"]) == (6, 2)
    assert (ref["image_count"], ref["class_count"]) == (3, 1)

    model = tf.keras.models.load_model(
        tmp_path / "models" / "cnn_unlearning" / f"baseline_seed{SEED}" / "model.keras"
    )
    assert model.output_shape[-1] == 100

    bad_rows = [dict(row, split="train_retain", group="dog") for row in rows]
    bad_manifest = tmp_path / "dog_in_retain.csv"
    write_manifest(bad_manifest, bad_rows)
    with pytest.raises(ValueError, match="dog row"):
        run_wrapper("train_reference.py", bad_manifest, root, cfg, monkeypatch)

    result = subprocess.run(
        [
            sys.executable,
            str(SCRIPTS / "train_baseline.py"),
            "--root", str(root),
            "--manifest", str(manifest),
        ],
        capture_output=True,
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
    )
    assert result.returncode != 0
