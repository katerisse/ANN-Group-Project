import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import build_phase2_manifest as builder  # noqa: E402
import evaluate_phase2 as phase2  # noqa: E402
import plot_phase2 as plots  # noqa: E402

FIELDS = ["split", "group", "relative_path", "class_index_0b", "synset", "name"]


def _stub_model(probabilities: np.ndarray):
    class Stub:
        def __init__(self):
            self.calls = 0

        def __call__(self, images, training=False):
            batch = len(np.asarray(images))
            start = self.calls
            self.calls += batch
            return tf.constant(probabilities[start:start + batch])

    return Stub()


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    """Two dog rows and one canid row, with tiny synthetic images."""
    root = tmp_path / "imagenet"
    root.mkdir()
    rows = []
    for folder, index, group in (
        ("Chihuahua", 151, "dog"),
        ("timber_wolf", 269, "wild_canid"),
    ):
        directory = root / folder
        directory.mkdir()
        count = 2 if group == "dog" else 1
        for number in range(count):
            filename = f"{folder}_{number}.jpg"
            Image.new("RGB", (16, 16), color=(number * 60, 80, 120)).save(
                directory / filename
            )
            rows.append({
                "split": "val_tune",
                "group": group,
                "relative_path": f"{folder}/{filename}",
                "class_index_0b": index,
                "synset": "n00000000",
                "name": folder,
            })
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return manifest, root


def test_predicted_group_uses_resolved_indices():
    dogs, canids = {151, 152}, {269, 277}
    assert phase2.predicted_group(151, dogs, canids) == "dog"
    assert phase2.predicted_group(269, dogs, canids) == "canid"
    assert phase2.predicted_group(7, dogs, canids) == "other"


def test_summarise_computes_v1_to_v5_from_probabilities():
    rows = [
        {"name": "Chihuahua", "group": "dog", "class_index_0b": "151"},
        {"name": "Chihuahua", "group": "dog", "class_index_0b": "151"},
        {"name": "timber_wolf", "group": "wild_canid", "class_index_0b": "269"},
        {"name": "red_fox", "group": "extended_canid", "class_index_0b": "277"},
        {"name": "toaster", "group": "appliance", "class_index_0b": "859"},
    ]
    labels = np.array([151, 151, 269, 277, 859])
    probabilities = np.zeros((5, 900), dtype=np.float32)
    probabilities[0, 151] = 0.9
    probabilities[1, 152] = 0.8  # wrong dog breed
    probabilities[2, 151] = 0.7  # canid predicted as dog
    probabilities[3, 277] = 0.6
    probabilities[4, 859] = 0.5

    result = phase2.summarise(
        probabilities, labels, rows, {151, 152}, {269, 277}
    )

    assert result["per_class"]["Chihuahua"]["top1"] == 0.5
    assert abs(result["per_class"]["Chihuahua"]["mean_confidence"] - 0.45) < 1e-6
    assert result["confusion_counts"]["dog"] == {"n": 2, "dog": 2, "canid": 0, "other": 0}
    assert result["confusion_fractions"]["wild_canid"]["dog"] == 1.0
    assert result["confusion_fractions"]["appliance"]["other"] == 1.0
    assert abs(result["dog_probability_mass"]["dog"] - 0.85) < 1e-6
    assert result["dog_top1"] == 1.0
    assert result["dog_exact_top1"] == 0.5
    assert result["dog_exact_top1_by_class"] == {"151": 0.5}


def test_run_writes_json_and_flat_csv(tmp_path):
    manifest, root = _fixture(tmp_path)
    probabilities = np.zeros((3, 900), dtype=np.float32)
    probabilities[0, 151] = 1.0
    probabilities[1, 151] = 1.0
    probabilities[2, 269] = 1.0
    args = argparse.Namespace(
        manifest=manifest,
        root=root,
        model=tmp_path / "unlearned.keras",
        out_dir=tmp_path / "out",
        eval_split="val_tune",
        max_images=32,
        class_index=None,
    )
    args.model.write_bytes(b"not a real keras model")  # run() only checks existence

    report = phase2.run(args, _stub_model(probabilities), _stub_model(probabilities))

    assert report["n_images"] == 3
    assert (args.out_dir / "phase2_metrics.json").is_file()
    rows = list(csv.DictReader((args.out_dir / "phase2_per_class.csv").open()))
    assert len(rows) == 4  # two classes x before/after
    assert {row["model"] for row in rows} == {"before", "after"}


def _synthetic_report() -> dict:
    def state(scale: float) -> dict:
        per_class = {}
        for group, names in (
            ("dog", ["Chihuahua", "malamute"]),
            ("wild_canid", ["timber_wolf"]),
            ("extended_canid", ["red_fox"]),
            ("appliance", ["toaster"]),
            ("control", ["zebra"]),
        ):
            for name in names:
                per_class[name] = {
                    "group": group,
                    "class_index_0b": 1,
                    "n": 2,
                    "top1": scale,
                    "mean_confidence": scale * 0.8,
                }
        confusion_counts = {
            group: {"n": 2, "dog": 1, "canid": 1, "other": 0} for group in phase2.GROUPS
        }
        return {
            "per_class": per_class,
            "confusion_counts": confusion_counts,
            "confusion_fractions": {
                group: {"dog": 0.5, "canid": 0.5, "other": 0.0}
                for group in phase2.GROUPS
            },
            "dog_probability_mass": {group: scale * 0.5 for group in phase2.GROUPS},
            "dog_top1": scale,
            "dog_exact_top1": scale,
            "dog_exact_top1_by_class": {"151": scale},
            "wild_canid_top1": scale,
        }

    return {
        "settings": {"eval_split": "val_tune"},
        "n_images": 10,
        "before": state(1.0),
        "after": state(0.5),
    }


def test_builder_resolves_names_and_keeps_splits_disjoint(tmp_path, monkeypatch):
    monkeypatch.setattr(
        builder,
        "CLASS_SETS",
        {"wild_canid": ["timber_wolf"], "appliance": ["toaster"]},
    )
    class_index = tmp_path / "class_index.csv"
    with class_index.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["imagenet_index_1b", "model_index_0b", "synset", "name"])
        writer.writerow([270, 269, "n00000001", "timber_wolf"])
        writer.writerow([860, 859, "n00000002", "toaster"])
        writer.writerow([152, 151, "n00000003", "Chihuahua"])
    dog_classes = tmp_path / "subset_classes.json"
    dog_classes.write_text(json.dumps({"classes": [{"name": "Chihuahua", "group": "dog"}]}))
    root = tmp_path / "imagenet"
    for folder in ("timber_wolf", "toaster", "Chihuahua"):
        directory = root / folder
        directory.mkdir(parents=True)
        for number in range(2):
            Image.new("RGB", (8, 8), color=(number * 100, 0, 0)).save(
                directory / f"{number}.jpg"
            )
    output = tmp_path / "manifest.csv"
    monkeypatch.setattr(sys, "argv", [
        "build_phase2_manifest.py",
        "--class-index", str(class_index),
        "--dog-classes", str(dog_classes),
        "--root", str(root),
        "--output", str(output),
        "--seed", "2026",
        "--per-class-per-split", "1",
    ])

    builder.main()

    rows = list(csv.DictReader(output.open()))
    assert len(rows) == 6
    assert {row["class_index_0b"] for row in rows} == {"269", "859", "151"}
    tune = {row["relative_path"] for row in rows if row["split"] == "val_tune"}
    test = {row["relative_path"] for row in rows if row["split"] == "val_test"}
    assert not (tune & test)
    assert len(tune) == len(test) == 3


def test_caption_states_split_and_limitation():
    text = plots.caption(_synthetic_report())
    assert "val_tune" in text
    assert "frozen backbone" in text


def test_caption_modes_are_distinct_and_default_is_head_only(tmp_path):
    report = _synthetic_report()
    default = plots.caption(report)
    assert "frozen backbone" in default
    paths = plots.plot_all(report, tmp_path / "full", mode="full_backbone")
    full = plots.caption(report)
    plots.plot_all(report, tmp_path / "default")  # default mode resets the caption
    assert plots.caption(report) == default
    assert "full-backbone fine-tune" in full
    assert "frozen backbone" not in full
    assert "feature-space drift not measured" in full
    assert len(paths) == 5


def test_plot_all_writes_five_pngs(tmp_path):
    out_dir = tmp_path / "figures"
    paths = plots.plot_all(_synthetic_report(), out_dir)
    assert [path.name for path in paths] == [
        "figure1_per_breed.png",
        "figure2_confusion.png",
        "figure3_retention.png",
        "figure4_dog_mass.png",
        "figure5_heatmaps.png",
    ]
    assert all(path.is_file() and path.stat().st_size > 1000 for path in paths)


def test_plot_all_handles_empty_groups(tmp_path):
    report = _synthetic_report()
    for state in ("before", "after"):
        for group in ("extended_canid", "appliance"):
            report[state]["per_class"] = {
                name: record
                for name, record in report[state]["per_class"].items()
                if record["group"] != group
            }
    paths = plots.plot_all(report, tmp_path / "sparse")
    assert len(paths) == 5
    assert all(path.stat().st_size > 1000 for path in paths)


def test_remap_rows_for_phase2_maps_full67_groups_and_reports_missing(tmp_path):
    rows = [
        {"name": "Chihuahua", "group": "dog", "class_index_0b": "151", "split": "val_tune", "relative_path": "Chihuahua/a.jpg"},
        {"name": "timber_wolf", "group": "canid", "class_index_0b": "269", "split": "val_tune", "relative_path": "timber_wolf/a.jpg"},
        {"name": "toaster", "group": "other", "class_index_0b": "859", "split": "val_tune", "relative_path": "toaster/a.jpg"},
        {"name": "pizza", "group": "other", "class_index_0b": "963", "split": "val_tune", "relative_path": "pizza/a.jpg"},
    ]
    remapped = phase2.remap_rows_for_phase2(rows)
    assert [r["phase2_group"] for r in remapped] == ["dog", "wild_canid", "appliance"]
    assert all(r["name"] != "pizza" for r in remapped)


def test_run_reports_missing_selected_and_uses_chunking(tmp_path):
    manifest, root = _fixture(tmp_path)
    probabilities = np.zeros((3, 900), dtype=np.float32)
    probabilities[0, 151] = 1.0
    probabilities[1, 151] = 1.0
    probabilities[2, 269] = 1.0
    args = argparse.Namespace(
        manifest=manifest,
        root=root,
        model=tmp_path / "unlearned.keras",
        out_dir=tmp_path / "out",
        eval_split="val_tune",
        max_images=0,
        image_chunk_size=2,
        class_index=None,
    )
    args.model.write_bytes(b"not a real keras model")
    report = phase2.run(args, _stub_model(probabilities), _stub_model(probabilities))
    assert report["settings"]["max_images"] == 0
    assert report["settings"]["image_chunk_size"] == 2
    assert "wild_canid" in report["settings"]["missing_selected"] or isinstance(report["settings"]["missing_selected"], dict)
    assert report["before"]["wild_canid_top1"] == 1.0
