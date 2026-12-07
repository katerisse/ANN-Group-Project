#!/usr/bin/env python3
"""Build the local evaluation manifest for issue #79.

Uses #64's pre-registered class names verbatim, resolves each name to an
ImageNet index through manifests/class_index.csv, and reads JPGs from the
local canonical ImageNet folder root. The dog classes come from #67's
committed subset_classes.json. No numeric index is hardcoded here.

The generated CSV is a small local fixture (2 images per class per split),
not a canonical ImageNet manifest. Keep it out of git.

The output contains only val_tune and val_test rows; no training rows are
needed because the unlearned model is already saved by #74.
"""

import argparse
import csv
import json
import random
from pathlib import Path

FIELDS = [
    "split", "source_split", "relative_path", "class_index_1b",
    "class_index_0b", "synset", "name", "group",
]

# Verbatim from issue #64 "Selected Classes".
CLASS_SETS = {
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


def folder_for(name: str) -> str:
    """Local ImageNet folders replace hyphens and apostrophes with underscores."""
    return name.replace("-", "_").replace("'", "_")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--class-index", type=Path, required=True)
    parser.add_argument("--dog-classes", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--per-class-per-split", type=int, default=2)
    args = parser.parse_args()

    with args.class_index.open(newline="", encoding="utf-8") as handle:
        index_by_name = {row["name"]: row for row in csv.DictReader(handle)}
    selection = json.loads(args.dog_classes.read_text())
    dog_names = [c["name"] for c in selection["classes"] if c["group"] == "dog"]

    groups = dict(CLASS_SETS)
    groups["dog"] = dog_names
    all_names = [name for names in groups.values() for name in names]
    if len(all_names) != len(set(all_names)):
        raise ValueError("a class name appears in more than one group")

    rows = []
    for group, names in groups.items():
        for name in names:
            info = index_by_name.get(name)
            if info is None:
                raise KeyError(f"name not found in class_index.csv: {name}")
            class_dir = args.root / folder_for(name)
            if not class_dir.is_dir():
                raise FileNotFoundError(f"class folder missing: {class_dir}")
            files = sorted(
                p.name for p in class_dir.iterdir()
                if p.suffix.lower() in (".jpg", ".jpeg")
            )
            rng = random.Random(f"{args.seed}:{name}")
            rng.shuffle(files)
            if len(files) < 2 * args.per_class_per_split:
                raise ValueError(f"not enough images for {name}: {len(files)}")
            for split_index, split in enumerate(("val_tune", "val_test")):
                start = split_index * args.per_class_per_split
                for filename in files[start:start + args.per_class_per_split]:
                    rows.append({
                        "split": split,
                        "source_split": "phase2_eval_local",
                        "relative_path": f"{folder_for(name)}/{filename}",
                        "class_index_1b": info["imagenet_index_1b"],
                        "class_index_0b": info["model_index_0b"],
                        "synset": info["synset"],
                        "name": name,
                        "group": group,
                    })

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    split_counts: dict[str, int] = {}
    group_counts: dict[str, int] = {}
    for row in rows:
        split_counts[row["split"]] = split_counts.get(row["split"], 0) + 1
        group_counts[row["group"]] = group_counts.get(row["group"], 0) + 1
    print(f"wrote {len(rows)} rows to {args.output}")
    print("splits:", split_counts)
    print("groups:", group_counts)
    print("classes:", len(all_names), "dogs:", len(dog_names))


if __name__ == "__main__":
    main()
