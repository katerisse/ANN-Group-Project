"""Build the fixed 100-class CNN unlearning subset and its filtered manifest."""

from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict
from pathlib import Path

from unlearning.classes import ClassIndex, Group, load_class_index
from unlearning.splits import FIELDS, ManifestRow, load_manifest

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLASSES_DIR = ROOT / "manifests" / "cnn_unlearning"
SUBSET_COUNTS = ((Group.DOG, 25), (Group.CANID, 5), (Group.OTHER, 70))


def select_classes(index: ClassIndex, seed: int) -> list[int]:
    """Sample the fixed group counts; the manifest is deliberately not an input."""
    rng = random.Random(seed)
    chosen: list[int] = []
    for group, count in SUBSET_COUNTS:
        chosen.extend(rng.sample(sorted(index.indices(group)), count))
    return sorted(chosen)


def write_classes(index: ClassIndex, ids: list[int], seed: int, out_dir: Path) -> None:
    entries = [
        {"imagenet_index": i, "name": index.get(i).name, "group": index.group(i).value}
        for i in ids
    ]
    body = ",\n".join("    " + json.dumps(entry) for entry in entries)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "subset_classes.json").write_text(
        f'{{\n  "seed": {seed},\n  "classes": [\n{body}\n  ]\n}}\n', encoding="utf-8"
    )
    mapping = {str(i): rank for rank, i in enumerate(ids)}
    (out_dir / "subset_class_index.json").write_text(
        json.dumps(mapping) + "\n", encoding="utf-8"
    )


def write_filtered_manifest(
    rows: list[ManifestRow], ids: list[int], out_dir: Path
) -> int:
    selected = set(ids)
    kept = [row for row in rows if row.class_index_0b in selected]
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "subset_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(asdict(row) for row in kept)
    return len(kept)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--classes-dir", type=Path, default=DEFAULT_CLASSES_DIR)
    args = parser.parse_args()

    index = load_class_index()
    ids = select_classes(index, args.seed)
    write_classes(index, ids, args.seed, args.classes_dir)
    kept = write_filtered_manifest(load_manifest(args.manifest), ids, args.out_dir)
    print(f"selected {len(ids)} classes; kept {kept} manifest rows in {args.out_dir}")


if __name__ == "__main__":
    main()
