#!/usr/bin/env python3
"""Aggregate per-seed evaluation CSVs into mean +/- std with bootstrap CIs."""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from clip_unlearning.metrics import bootstrap_ci  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-glob", default="results/tables/main_seed*.csv")
    parser.add_argument("--output", default="results/tables/main.csv")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = sorted(Path(path) for path in glob.glob(args.input_glob))
    if not paths:
        raise SystemExit(f"No files matched {args.input_glob}")

    frames = [pd.read_csv(path) for path in paths]
    combined = pd.concat(frames, ignore_index=True)
    value_columns = [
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

    output_rows: list[dict[str, object]] = []
    for metric, group in combined.groupby("metric", sort=True):
        row: dict[str, object] = {
            "metric": metric,
            "num_seeds": int(len(group)),
            "lower_is_better": bool(group["lower_is_better"].iloc[0]),
        }
        for column in value_columns:
            values = group[column].to_numpy(dtype=np.float64)
            finite = values[np.isfinite(values)]
            row[f"{column}_mean"] = float(finite.mean()) if finite.size else np.nan
            row[f"{column}_std"] = float(finite.std(ddof=1)) if finite.size > 1 else 0.0
            if finite.size:
                low, high = bootstrap_ci(finite, n_samples=args.bootstrap_samples, seed=len(metric))
                row[f"{column}_ci_low"] = low
                row[f"{column}_ci_high"] = high
            else:
                row[f"{column}_ci_low"] = np.nan
                row[f"{column}_ci_high"] = np.nan
        output_rows.append(row)

    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(output_rows).to_csv(output, index=False)
    print(f"wrote {output} from {len(paths)} seed files")


if __name__ == "__main__":
    main()
