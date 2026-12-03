#!/usr/bin/env python3
"""Aggregate per-seed evaluation CSVs into mean +/- std with bootstrap CIs."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clip_unlearning.metrics import bootstrap_ci  # noqa: E402

VALUE_COLUMNS = [
    "baseline",
    "baseline_ci_low",
    "baseline_ci_high",
    "unlearned",
    "unlearned_ci_low",
    "unlearned_ci_high",
    "delta",
    "delta_std",
    "delta_ci_low",
    "delta_ci_high",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", default="results/tables/main_seed*.csv")
    parser.add_argument("--output", default="results/tables/main.csv")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument(
        "--resource-glob",
        default=None,
        help="Evaluation sidecar glob; defaults to the input glob with a .json suffix.",
    )
    parser.add_argument(
        "--resource-output",
        default=None,
        help="Resource-table path; defaults to <output stem>_resources.csv.",
    )
    return parser.parse_args()


def stable_bootstrap_seed(metric: str) -> int:
    """Stable per-metric seed so repeated aggregation is deterministic."""
    return int.from_bytes(hashlib.sha256(metric.encode("utf-8")).digest()[:4], "big")


def _validate_seed_frames(frames: list[pd.DataFrame]) -> list[int]:
    if not frames:
        raise ValueError("No seed frames were supplied")
    seeds: list[int] = []
    for index, frame in enumerate(frames):
        if "seed" not in frame.columns:
            raise ValueError(f"Seed frame {index} has no seed column")
        unique = frame["seed"].dropna().unique()
        if len(unique) != 1:
            raise ValueError(f"Seed frame {index} must contain exactly one unique seed, found {len(unique)}")
        seeds.append(int(unique[0]))
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"Duplicate seed files detected: {seeds}")
    if len(seeds) < 2:
        raise ValueError(f"At least two unique seeds are required, found {len(seeds)}")
    return seeds


def aggregate_frames(
    frames: list[pd.DataFrame],
    *,
    bootstrap_samples: int = 1000,
) -> pd.DataFrame:
    """Aggregate one row per metric per seed into seed-level statistics.

    The aggregate CIs are over seed-level point estimates. Per-seed sample-level
    CIs remain in the input files; this table preserves their ``ci_scope``.
    """
    _validate_seed_frames(frames)
    combined = pd.concat(frames, ignore_index=True)
    for column in ("metric", "lower_is_better"):
        if column not in combined.columns:
            raise ValueError(f"Evaluation CSVs must contain a {column!r} column")
    available_columns = [column for column in VALUE_COLUMNS if column in combined.columns]
    if not available_columns:
        raise ValueError("Evaluation CSVs contain no aggregateable value columns")

    output_rows: list[dict[str, object]] = []
    for metric, group in combined.groupby("metric", sort=True):
        seed_count = int(group["seed"].nunique())
        if seed_count != len(group):
            raise ValueError(f"Metric {metric!r} has duplicate rows for a seed")
        if seed_count < 2:
            raise ValueError(f"Metric {metric!r} needs at least two unique seeds, found {seed_count}")
        lower_values = group["lower_is_better"].dropna().unique()
        if len(lower_values) != 1:
            raise ValueError(f"Metric {metric!r} has inconsistent lower_is_better values")
        scopes = group["ci_scope"].dropna().astype(str).unique() if "ci_scope" in group else []
        scope = str(scopes[0]) if len(scopes) == 1 else "mixed"

        row: dict[str, object] = {
            "metric": metric,
            "num_seeds": seed_count,
            "ci_scope": scope,
            "aggregate_ci_scope": "seed",
            "lower_is_better": bool(lower_values[0]),
        }
        if "n" in group.columns:
            sizes = group["n"].to_numpy(dtype=np.float64)
            sizes = sizes[np.isfinite(sizes)]
            row["n_min"] = int(sizes.min()) if sizes.size else 0
            row["n_max"] = int(sizes.max()) if sizes.size else 0
        for column in available_columns:
            values = group[column].to_numpy(dtype=np.float64)
            finite = values[np.isfinite(values)]
            row[f"{column}_mean"] = float(finite.mean()) if finite.size else np.nan
            row[f"{column}_std"] = float(finite.std(ddof=1)) if finite.size > 1 else np.nan
            if finite.size >= 2:
                low, high = bootstrap_ci(
                    finite,
                    n_samples=bootstrap_samples,
                    seed=stable_bootstrap_seed(metric),
                )
                row[f"{column}_ci_low"] = low
                row[f"{column}_ci_high"] = high
            else:
                row[f"{column}_ci_low"] = np.nan
                row[f"{column}_ci_high"] = np.nan
        output_rows.append(row)
    return pd.DataFrame(output_rows)


def build_resource_table(paths: list[Path]) -> pd.DataFrame:
    """Build a companion table from evaluation sidecars."""
    rows: list[dict[str, object]] = []
    for path in paths:
        if not path.is_file():
            continue
        payload = json.loads(path.read_text())
        trainable = payload.get("trainable_parameters") or {}
        names = trainable.get("names") or []
        rows.append(
            {
                "seed": payload.get("seed"),
                "source_json": str(path),
                "device": payload.get("device"),
                "git_sha": payload.get("git_sha"),
                "eval_runtime_seconds": payload.get("eval_runtime_seconds"),
                "total_runtime_seconds": payload.get("total_runtime_seconds"),
                "peak_memory_bytes": payload.get("peak_memory_bytes"),
                "peak_memory_mib": payload.get("peak_memory_mib"),
                "trainable_parameter_count": trainable.get("count"),
                "trainable_parameter_names": ";".join(str(name) for name in names),
                "embeddings_manifest_sha256": payload.get("embeddings_manifest_sha256"),
                "package_versions": json.dumps(payload.get("package_versions", {}), sort_keys=True),
            }
        )
    columns = [
        "seed",
        "source_json",
        "device",
        "git_sha",
        "eval_runtime_seconds",
        "total_runtime_seconds",
        "peak_memory_bytes",
        "peak_memory_mib",
        "trainable_parameter_count",
        "trainable_parameter_names",
        "embeddings_manifest_sha256",
        "package_versions",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows, columns=columns).sort_values("seed", kind="stable").reset_index(drop=True)


def main() -> None:
    args = parse_args()
    paths = sorted(Path(path) for path in glob.glob(args.input_glob))
    if not paths:
        raise SystemExit(f"No files matched {args.input_glob}")

    frames = [pd.read_csv(path) for path in paths]
    try:
        aggregate = aggregate_frames(frames, bootstrap_samples=args.bootstrap_samples)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    aggregate.to_csv(output, index=False)

    resource_glob = args.resource_glob or str(Path(args.input_glob).with_suffix(".json"))
    resource_paths = sorted(Path(path) for path in glob.glob(resource_glob))
    resources = build_resource_table(resource_paths)
    resource_output = (
        Path(args.resource_output).expanduser()
        if args.resource_output
        else output.with_name(f"{output.stem}_resources.csv")
    )
    resource_output.parent.mkdir(parents=True, exist_ok=True)
    resources.to_csv(resource_output, index=False)
    if not resource_paths:
        print(f"warning: no evaluation sidecars matched {resource_glob}", file=sys.stderr)
    print(f"wrote {output} from {len(paths)} seed files")
    print(f"wrote {resource_output} from {len(resources)} evaluation sidecars")


if __name__ == "__main__":
    main()
