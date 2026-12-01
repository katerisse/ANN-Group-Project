"""Tests for the fixed 100-class CNN unlearning subset builder."""

import csv
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from unlearning.classes import load_class_index
from unlearning.splits import FIELDS

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "cnn_unlearning" / "build_subset.py"
PROXY = ROOT / "manifests" / "phase1_proxy.csv"
COMMITTED = ROOT / "manifests" / "cnn_unlearning"
OUTPUTS = ("subset_classes.json", "subset_class_index.json", "subset_manifest.csv")


def run(seed: int, out_dir: Path, manifest: Path = PROXY) -> dict[str, bytes]:
    subprocess.run(
        [
            sys.executable, str(SCRIPT), "--seed", str(seed),
            "--manifest", str(manifest), "--out-dir", str(out_dir),
            "--classes-dir", str(out_dir),
        ],
        check=True,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
    )
    return {name: (out_dir / name).read_bytes() for name in OUTPUTS}


def entries(out_dir: Path) -> list[dict]:
    return json.loads((out_dir / "subset_classes.json").read_text())["classes"]


def write_manifest(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_same_seed_is_byte_identical(tmp_path: Path) -> None:
    assert run(2026, tmp_path / "a") == run(2026, tmp_path / "b")


def test_different_seed_changes_selection(tmp_path: Path) -> None:
    run(2026, tmp_path / "a")
    run(2027, tmp_path / "b")
    assert entries(tmp_path / "a") != entries(tmp_path / "b")


def test_selection_ignores_manifest(tmp_path: Path) -> None:
    with_manifest = run(2026, tmp_path / "a")
    write_manifest(tmp_path / "empty.csv", [])
    without_rows = run(2026, tmp_path / "b", tmp_path / "empty.csv")
    for name in OUTPUTS[:2]:
        assert with_manifest[name] == without_rows[name]


def test_exact_counts_and_index(tmp_path: Path) -> None:
    run(2026, tmp_path)
    classes = entries(tmp_path)
    assert len(classes) == 100
    assert Counter(e["group"] for e in classes) == {"dog": 25, "canid": 5, "other": 70}
    assert len({e["imagenet_index"] for e in classes}) == 100
    index = load_class_index()
    assert all(e["name"] == index.get(e["imagenet_index"]).name for e in classes)
    assert all(e["group"] == index.group(e["imagenet_index"]).value for e in classes)
    mapping = json.loads((tmp_path / "subset_class_index.json").read_text())
    assert sorted(mapping.values()) == list(range(100))
    assert set(mapping) == {str(e["imagenet_index"]) for e in classes}


def test_manifest_keeps_only_selected_classes_and_splits(tmp_path: Path) -> None:
    run(2026, tmp_path / "selection")
    chosen = {e["imagenet_index"] for e in entries(tmp_path / "selection")}
    selected = min(chosen)
    unselected = next(i for i in range(1000) if i not in chosen)
    rows = [
        {"split": "train_forget", "source_split": "train", "relative_path": "a.jpg",
         "class_index_1b": selected + 1, "class_index_0b": selected,
         "synset": "n1", "name": "selected_dog", "group": "dog"},
        {"split": "val_test", "source_split": "val", "relative_path": "b.jpg",
         "class_index_1b": selected + 1, "class_index_0b": selected,
         "synset": "n1", "name": "selected_dog", "group": "dog"},
        {"split": "train_retain", "source_split": "train", "relative_path": "c.jpg",
         "class_index_1b": unselected + 1, "class_index_0b": unselected,
         "synset": "n2", "name": "unselected_other", "group": "other"},
    ]
    write_manifest(tmp_path / "in.csv", rows)
    run(2026, tmp_path / "out", tmp_path / "in.csv")
    kept = list(csv.DictReader((tmp_path / "out" / "subset_manifest.csv").open()))
    assert [r["relative_path"] for r in kept] == ["a.jpg", "b.jpg"]
    assert [r["split"] for r in kept] == ["train_forget", "val_test"]


def test_committed_selection_matches_seed_2026(tmp_path: Path) -> None:
    run(2026, tmp_path)
    for name in OUTPUTS[:2]:
        assert (tmp_path / name).read_bytes() == (COMMITTED / name).read_bytes()
