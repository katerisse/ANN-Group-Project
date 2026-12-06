"""Evaluate CNN unlearning models on the fixed 100-class subset."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def load_index_mapping(index_path: Path) -> dict[int, int]:
    """Map original ImageNet class index to remapped 0-99 label."""
    data = load_json(index_path)
    return {int(original): int(remapped) for original, remapped in data.items()}


def load_subset_metadata(index_path: Path) -> tuple[int | None, list[dict], list[dict]]:
    """Return subset seed, class list, and per-class metadata ordered by label.

    Uses subset_classes.json from the same folder as the index for the seed and
    class list. Per-class metadata is built from subset_classes.json plus the
    index mapping so every subset class is included.
    """
    index_map = load_index_mapping(index_path)
    classes_path = index_path.parent / "subset_classes.json"
    subset = load_json(classes_path)
    subset_seed = subset.get("seed")
    class_list = subset.get("classes", [])

    class_meta: list[dict] = []
    for entry in class_list:
        original = int(entry["imagenet_index"])
        class_meta.append(
            {
                "remapped_label": index_map[original],
                "imagenet_index": original,
                "name": entry["name"],
                "group": entry["group"],
            }
        )

    class_meta.sort(key=lambda row: row["remapped_label"])
    return subset_seed, class_list, class_meta


def remap_labels(labels_original: np.ndarray, index_map: dict[int, int]) -> np.ndarray:
    """Remap original ImageNet labels to 0-99 using the subset index mapping."""
    remapped = np.empty_like(labels_original)
    for i, value in enumerate(labels_original.tolist()):
        remapped[i] = index_map[int(value)]
    return remapped


def compute_metrics(
    logits: np.ndarray,
    labels_remapped: np.ndarray,
    class_meta: list[dict],
) -> tuple[dict, list[dict]]:
    """Compute overall/retained/dog-group/canid and per-class metrics."""
    predictions = np.argmax(logits, axis=1)
    labels = np.asarray(labels_remapped)
    correct = predictions == labels

    group_by_label = {entry["remapped_label"]: entry["group"] for entry in class_meta}

    def slice_metrics(mask: np.ndarray) -> tuple[int, int, float | None]:
        total = int(mask.sum())
        correct_count = int(correct[mask].sum())
        accuracy = float(correct_count / total) if total > 0 else None
        return correct_count, total, accuracy

    overall_mask = np.ones(len(labels), dtype=bool)
    retained_mask = np.array(
        [group_by_label[int(label)] != "dog" for label in labels],
        dtype=bool,
    )
    dog_mask = np.array(
        [group_by_label[int(label)] == "dog" for label in labels],
        dtype=bool,
    )
    canid_mask = np.array(
        [group_by_label[int(label)] == "canid" for label in labels],
        dtype=bool,
    )

    overall_correct, overall_total, overall_top1 = slice_metrics(overall_mask)
    retained_correct, retained_total, retained_top1 = slice_metrics(retained_mask)
    dog_correct, dog_total, dog_top1 = slice_metrics(dog_mask)
    canid_correct, canid_total, canid_accuracy = slice_metrics(canid_mask)

    per_class_rows: list[dict] = []
    for entry in class_meta:
        label = entry["remapped_label"]
        class_mask = labels == label
        class_correct, class_total, class_accuracy = slice_metrics(class_mask)
        per_class_rows.append(
            {
                "remapped_label": label,
                "imagenet_index": entry["imagenet_index"],
                "name": entry["name"],
                "group": entry["group"],
                "n_correct": class_correct,
                "n_total": class_total,
                "accuracy": class_accuracy,
            }
        )

    summary = {
        "overall_top1": overall_top1,
        "overall_correct": overall_correct,
        "overall_total": overall_total,
        "retained_non_dog_micro_top1": retained_top1,
        "retained_correct": retained_correct,
        "retained_total": retained_total,
        "dog_group_top1": dog_top1,
        "dog_group_correct": dog_correct,
        "dog_group_total": dog_total,
        "canid_accuracy": canid_accuracy,
        "canid_correct": canid_correct,
        "canid_total": canid_total,
    }
    return summary, per_class_rows


def collect_logits(model, dataset) -> tuple[np.ndarray, np.ndarray]:
    """Run a dataset once and stack logits and original labels."""
    logits = []
    labels = []
    for images, batch_labels in dataset:
        logits.append(model(images, training=False).numpy())
        labels.append(batch_labels.numpy())
    return np.concatenate(logits), np.concatenate(labels)


def model_name_from_path(model_path: Path) -> str:
    """Use the parent folder name so model.keras files do not collide."""
    return model_path.parent.name


def write_per_class_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "remapped_label",
        "imagenet_index",
        "name",
        "group",
        "n_correct",
        "n_total",
        "accuracy",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_eval_dataset_for_subset(manifest_path: Path, root: Path, batch_size: int = 32):
    """Build the val_test eval dataset and resize images to 64x64."""
    from cnn_unlearning.data import resize_to_64
    from unlearning.data.tfdata import build_eval_dataset

    dataset = build_eval_dataset(
        manifest_path=manifest_path,
        root=root,
        split="val_test",
        batch_size=batch_size,
        shuffle=False,
    )
    return resize_to_64(dataset)


def evaluate_model(
    model_path: Path,
    manifest_path: Path,
    root: Path,
    class_meta: list[dict],
    index_map: dict[int, int],
    batch_size: int = 32,
) -> tuple[dict, list[dict]]:
    """Evaluate one saved model and return its summary and per-class rows."""
    import keras

    model = keras.models.load_model(model_path)
    dataset = build_eval_dataset_for_subset(
        manifest_path=manifest_path,
        root=root,
        batch_size=batch_size,
    )
    logits, labels_original = collect_logits(model, dataset)
    labels = remap_labels(labels_original.astype(int), index_map)
    return compute_metrics(logits, labels, class_meta)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True, help="Model paths to evaluate")
    parser.add_argument("--manifest", required=True, help="Path to subset_manifest.csv")
    parser.add_argument("--index", required=True, help="Path to subset_class_index.json")
    parser.add_argument("--root", required=True, help="Dataset root directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest)
    index_path = Path(args.index)
    root = Path(args.root)
    model_paths = [Path(path) for path in args.models]

    subset_seed, class_list, class_meta = load_subset_metadata(index_path)
    index_map = load_index_mapping(index_path)

    out_dir = Path("artifacts/cnn_unlearning/eval")
    out_dir.mkdir(parents=True, exist_ok=True)

    model_summaries: dict[str, dict] = {}
    model_names: list[str] = []
    for model_path in model_paths:
        name = model_name_from_path(model_path)
        model_names.append(name)
        summary, per_class_rows = evaluate_model(
            model_path=model_path,
            manifest_path=manifest_path,
            root=root,
            class_meta=class_meta,
            index_map=index_map,
        )
        per_class_path = out_dir / f"per_class_{name}.csv"
        write_per_class_csv(per_class_rows, per_class_path)
        summary["per_class_csv"] = str(per_class_path)
        model_summaries[name] = summary

    output = {
        "subset_seed": subset_seed,
        "class_list": class_list,
        "manifest": str(manifest_path),
        "index": str(index_path),
        "root": str(root),
        "models": model_summaries,
    }

    summary_name = "summary_" + "_".join(model_names) + ".json"
    summary_path = out_dir / summary_name
    with summary_path.open("w") as handle:
        json.dump(output, handle, indent=2)
        handle.write("\n")

    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
