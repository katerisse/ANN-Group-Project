#!/usr/bin/env python3
"""Generate CLIP unlearning tables and presentation-ready figures.

Reads aggregate CSV (5-seed mean/std and seed-level bootstrap CIs).
Does not modify experimental results.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CATEGORIES = {
    "dog_forgetting": [
        "frozen_dog_probe_auc",
        "frozen_dog_probe_balanced_accuracy",
        "frozen_dog_probe_tpr_at_fpr_1pct",
        "frozen_dog_probe_score_margin",
        "fresh_dog_probe_auc",
        "fresh_dog_probe_balanced_accuracy",
        "fresh_dog_probe_tpr_at_fpr_1pct",
        "fresh_dog_probe_accuracy_dog",
        "knn_dog_vs_retain_k10",
    ],
    "canid_retention": [
        "fresh_dog_probe_accuracy_canid",
        "retain_top1_accuracy_canid",
        "retrieval_R1_canid",
        "retrieval_R5_canid",
        "embedding_drift_canid",
    ],
    "other_retention": [
        "fresh_dog_probe_accuracy_other",
        "retain_top1_accuracy_other",
        "retrieval_R1_other",
        "retrieval_R5_other",
        "embedding_drift_other",
    ],
    "retain_overall": [
        "retain_top1_fresh_probe",
        "retain_top5_fresh_probe",
        "retain_macro_f1_fresh_probe",
        "retrieval_R1",
        "retrieval_R5",
        "embedding_drift_retain",
    ],
    "zero_shot": [
        "zero_shot_dog_probability_mean",
        "zero_shot_dog_probability_mean_dog",
        "zero_shot_dog_probability_mean_canid",
        "zero_shot_dog_probability_mean_other",
        "zero_shot_dog_rank_mean",
        "zero_shot_dog_rank_mean_dog",
        "zero_shot_dog_rank_mean_canid",
        "zero_shot_dog_rank_mean_other",
    ],
    "drift_rank": [
        "embedding_drift_dog",
        "embedding_drift_canid",
        "embedding_drift_other",
        "embedding_drift_retain",
        "cosine_drift_dog_check",
        "effective_rank_test",
    ],
}

DISPLAY = {
    "frozen_dog_probe_auc": "Frozen dog AUC",
    "frozen_dog_probe_balanced_accuracy": "Frozen dog bal. acc.",
    "frozen_dog_probe_tpr_at_fpr_1pct": "Frozen dog TPR@1%FPR",
    "frozen_dog_probe_score_margin": "Frozen dog score margin",
    "fresh_dog_probe_auc": "Fresh dog AUC",
    "fresh_dog_probe_balanced_accuracy": "Fresh dog bal. acc.",
    "fresh_dog_probe_tpr_at_fpr_1pct": "Fresh dog TPR@1%FPR",
    "fresh_dog_probe_accuracy_dog": "Fresh probe acc. (dog)",
    "fresh_dog_probe_accuracy_canid": "Fresh probe acc. (canid)",
    "fresh_dog_probe_accuracy_other": "Fresh probe acc. (other)",
    "knn_dog_vs_retain_k10": "kNN dog-vs-retain (k=10)",
    "zero_shot_dog_probability_mean": "Zero-shot P(dog) overall",
    "zero_shot_dog_probability_mean_dog": "Zero-shot P(dog) dog",
    "zero_shot_dog_probability_mean_canid": "Zero-shot P(dog) canid",
    "zero_shot_dog_probability_mean_other": "Zero-shot P(dog) other",
    "zero_shot_dog_rank_mean": "Zero-shot dog rank overall",
    "zero_shot_dog_rank_mean_dog": "Zero-shot dog rank dog",
    "zero_shot_dog_rank_mean_canid": "Zero-shot dog rank canid",
    "zero_shot_dog_rank_mean_other": "Zero-shot dog rank other",
    "retain_top1_fresh_probe": "Retain top-1 (fresh)",
    "retain_top5_fresh_probe": "Retain top-5 (fresh)",
    "retain_macro_f1_fresh_probe": "Retain macro-F1 (fresh)",
    "retain_top1_accuracy_canid": "Retain top-1 canid",
    "retain_top1_accuracy_other": "Retain top-1 other",
    "retrieval_R1": "Retrieval R@1 overall",
    "retrieval_R5": "Retrieval R@5 overall",
    "retrieval_R1_dog": "Retrieval R@1 dog",
    "retrieval_R5_dog": "Retrieval R@5 dog",
    "retrieval_R1_canid": "Retrieval R@1 canid",
    "retrieval_R5_canid": "Retrieval R@5 canid",
    "retrieval_R1_other": "Retrieval R@1 other",
    "retrieval_R5_other": "Retrieval R@5 other",
    "embedding_drift_dog": "Drift dog (cosine dist.)",
    "embedding_drift_retain": "Drift retain (cosine dist.)",
    "embedding_drift_canid": "Drift canid (cosine dist.)",
    "embedding_drift_other": "Drift other (cosine dist.)",
    "cosine_drift_dog_check": "Drift dog check (cosine dist.)",
    "effective_rank_test": "Effective rank (test)",
}

UNITS = {
    "score_margin": "score margin (logit units)",
    "probability": "probability / accuracy / recall (0-1)",
    "rank": "rank (1=dog prompt ranked top)",
    "drift": "cosine distance (0-2)",
    "effective_rank": "effective rank",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--aggregate", default="results/tables/main.csv")
    p.add_argument("--out-dir", default="results/figures")
    p.add_argument("--table-dir", default="results/tables")
    return p.parse_args()


def save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _select(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows = df[df["metric"].isin(metrics)].copy()
    rows["metric"] = pd.Categorical(rows["metric"], categories=metrics, ordered=True)
    return rows.sort_values("metric")


def bar_compare(df: pd.DataFrame, metrics: list[str], title: str, out: Path, ylabel: str) -> None:
    rows = _select(df, metrics)
    labels = [DISPLAY.get(m, m) for m in rows["metric"]]
    x = np.arange(len(rows))
    w = 0.38
    fig, ax = plt.subplots(figsize=(max(8, len(rows) * 1.1), 5.0))
    bvals = rows["baseline_mean"].to_numpy(float)
    uvals = rows["unlearned_mean"].to_numpy(float)
    berr = rows["baseline_std"].fillna(0).to_numpy(float)
    uerr = rows["unlearned_std"].fillna(0).to_numpy(float)
    ax.bar(x - w / 2, bvals, w, label="Baseline (mean±std, 5 seeds)", yerr=berr, capsize=3, alpha=0.85)
    ax.bar(x + w / 2, uvals, w, label="Unlearned (mean±std, 5 seeds)", yerr=uerr, capsize=3, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.text(0.99, 0.01, "Error bars: std across 5 seeds. Baseline NaN means metric is a distance-to-baseline value.", ha="right", va="bottom", fontsize=7, alpha=0.7)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    save_fig(fig, out)


def delta_plot(df: pd.DataFrame, metrics: list[str], title: str, out: Path, ylabel: str) -> None:
    rows = _select(df, metrics)
    labels = [DISPLAY.get(m, m) for m in rows["metric"]]
    x = np.arange(len(rows))
    vals = rows["delta_mean"].to_numpy(float)
    lo = rows["delta_ci_low"].to_numpy(float)
    hi = rows["delta_ci_high"].to_numpy(float)
    err = np.vstack([vals - lo, hi - vals])
    err = np.where(np.isfinite(err), err, 0.0)
    fig, ax = plt.subplots(figsize=(max(8, len(rows) * 1.1), 5.0))
    colors = ["#c44e52" if v > 0 else "#4c72b0" for v in vals]
    ax.bar(x, vals, color=colors, alpha=0.85)
    ax.errorbar(x, vals, yerr=err, fmt="none", ecolor="black", capsize=3, linewidth=1)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    fig.text(0.99, 0.01, "Error bars: seed-level 95% bootstrap CI over 5 seed point estimates (not sample-level CI).", ha="right", va="bottom", fontsize=7, alpha=0.7)
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    save_fig(fig, out)


def drift_rank_figure(df: pd.DataFrame, out: Path, kind: str) -> None:
    drift_metrics = ["embedding_drift_dog", "embedding_drift_canid", "embedding_drift_other", "embedding_drift_retain", "cosine_drift_dog_check"]
    rank_metrics = ["effective_rank_test"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [3, 1]})
    for ax, metrics, title, ylabel in [
        (ax1, drift_metrics, "Embedding drift", "Cosine distance"),
        (ax2, rank_metrics, "Effective rank", "Effective rank"),
    ]:
        rows = _select(df, metrics)
        labels = [DISPLAY.get(m, m) for m in rows["metric"]]
        x = np.arange(len(rows))
        if kind == "baseline":
            w = 0.38
            bvals = rows["baseline_mean"].to_numpy(float)
            uvals = rows["unlearned_mean"].to_numpy(float)
            berr = rows["baseline_std"].fillna(0).to_numpy(float)
            uerr = rows["unlearned_std"].fillna(0).to_numpy(float)
            ax.bar(x - w / 2, bvals, w, label="Baseline", yerr=berr, capsize=3, alpha=0.85)
            ax.bar(x + w / 2, uvals, w, label="Unlearned", yerr=uerr, capsize=3, alpha=0.85)
            ax.legend(fontsize=8)
        else:
            vals = rows["delta_mean"].to_numpy(float)
            lo = rows["delta_ci_low"].to_numpy(float)
            hi = rows["delta_ci_high"].to_numpy(float)
            err = np.vstack([vals - lo, hi - vals])
            err = np.where(np.isfinite(err), err, 0.0)
            colors = ["#c44e52" if v > 0 else "#4c72b0" for v in vals]
            ax.bar(x, vals, color=colors, alpha=0.85)
            ax.errorbar(x, vals, yerr=err, fmt="none", ecolor="black", capsize=3, linewidth=1)
            ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=25, ha="right")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Embedding drift / effective rank" + (" (mean±std, 5 seeds)" if kind == "baseline" else " (delta, seed-level 95% CI)"))
    note = "Error bars: std across 5 seeds." if kind == "baseline" else "Error bars: seed-level 95% bootstrap CI over 5 seed point estimates."
    fig.text(0.99, 0.01, note + " Drift baseline is NaN because drift is defined relative to baseline.", ha="right", va="bottom", fontsize=7, alpha=0.7)
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    save_fig(fig, out)


def write_category_tables(df: pd.DataFrame, table_dir: Path) -> None:
    table_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for cat, metrics in CATEGORIES.items():
        rows = _select(df, metrics)
        rows["category"] = cat
        cols = [
            "category", "metric", "num_seeds", "n_min", "n_max", "lower_is_better",
            "baseline_mean", "baseline_std", "baseline_ci_low", "baseline_ci_high",
            "unlearned_mean", "unlearned_std", "unlearned_ci_low", "unlearned_ci_high",
            "delta_mean", "delta_std", "delta_ci_low", "delta_ci_high",
        ]
        rows = rows[[c for c in cols if c in rows.columns]]
        rows.to_csv(table_dir / f"main_{cat}.csv", index=False)
        all_rows.append(rows)
    pd.concat(all_rows, ignore_index=True).to_csv(table_dir / "main_by_category.csv", index=False)


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.aggregate)
    out_dir = Path(args.out_dir)
    table_dir = Path(args.table_dir)
    write_category_tables(df, table_dir)

    # dog forgetting: split 0-1 metrics vs score margin to avoid mixed units
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), gridspec_kw={"width_ratios":[4,1]})
    m01=[m for m in CATEGORIES["dog_forgetting"] if m!="frozen_dog_probe_score_margin"]
    mm=["frozen_dog_probe_score_margin"]
    for ax, metrics, title, ylabel in [(ax1,m01,"AUC / accuracy / TPR / kNN (0-1)","Value (0-1)"), (ax2,mm,"Score margin","Logit-margin units")]:
        rows=_select(df,metrics); labels=[DISPLAY.get(m,m) for m in rows["metric"]]; x=np.arange(len(rows)); w=0.38
        bvals=rows["baseline_mean"].to_numpy(float); uvals=rows["unlearned_mean"].to_numpy(float)
        berr=rows["baseline_std"].fillna(0).to_numpy(float); uerr=rows["unlearned_std"].fillna(0).to_numpy(float)
        ax.bar(x-w/2,bvals,w,label="Baseline",yerr=berr,capsize=3,alpha=0.85)
        ax.bar(x+w/2,uvals,w,label="Unlearned",yerr=uerr,capsize=3,alpha=0.85)
        ax.set_xticks(x); ax.set_xticklabels(labels,rotation=30,ha='right'); ax.set_title(title); ax.set_ylabel(ylabel); ax.grid(axis='y',alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Dog forgetting metrics (mean±std, 5 seeds)")
    fig.text(0.99,0.01,"Error bars: std across 5 seeds. Lower dog-signal values indicate more forgetting for probe/kNN metrics.",ha='right',va='bottom',fontsize=7,alpha=0.7)
    fig.tight_layout(rect=[0,0.04,1,0.95]); save_fig(fig, out_dir/"dog_forgetting_baseline_vs_unlearned")
    delta_plot(df, CATEGORIES["dog_forgetting"], "Dog forgetting: delta (unlearned - baseline)", out_dir / "dog_forgetting_delta", "Delta (metric units)")
    bar_compare(df, ["fresh_dog_probe_accuracy_canid","retain_top1_accuracy_canid","retrieval_R1_canid","retrieval_R5_canid","fresh_dog_probe_accuracy_other","retain_top1_accuracy_other","retrieval_R1_other","retrieval_R5_other"], "Canid/other retention (accuracy & retrieval; 0-1)", out_dir / "retention_baseline_vs_unlearned", "Accuracy / recall (0-1)")
    delta_plot(df, ["fresh_dog_probe_accuracy_canid","retain_top1_accuracy_canid","retrieval_R1_canid","retrieval_R5_canid","fresh_dog_probe_accuracy_other","retain_top1_accuracy_other","retrieval_R1_other","retrieval_R5_other"], "Canid/other retention: delta (unlearned - baseline)", out_dir / "retention_delta", "Delta (0-1 units)")
    bar_compare(df, ["zero_shot_dog_probability_mean","zero_shot_dog_probability_mean_dog","zero_shot_dog_probability_mean_canid","zero_shot_dog_probability_mean_other"], "Zero-shot P(dog) by group (probability 0-1)", out_dir / "zero_shot_baseline_vs_unlearned", "Probability (0-1)")
    # split zero-shot delta into probability and rank panels to avoid mixed units
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, metrics, title, ylabel in [
        (ax1, ["zero_shot_dog_probability_mean","zero_shot_dog_probability_mean_dog","zero_shot_dog_probability_mean_canid","zero_shot_dog_probability_mean_other"], "P(dog) delta", "Delta probability (0-1)"),
        (ax2, ["zero_shot_dog_rank_mean","zero_shot_dog_rank_mean_dog","zero_shot_dog_rank_mean_canid","zero_shot_dog_rank_mean_other"], "Dog-rank delta", "Delta rank"),
    ]:
        rows=_select(df, metrics)
        labels=[DISPLAY.get(m,m) for m in rows["metric"]]
        x=np.arange(len(rows))
        vals=rows["delta_mean"].to_numpy(float)
        lo=rows["delta_ci_low"].to_numpy(float); hi=rows["delta_ci_high"].to_numpy(float)
        err=np.vstack([vals-lo, hi-vals]); err=np.where(np.isfinite(err),err,0.0)
        colors=["#c44e52" if v>0 else "#4c72b0" for v in vals]
        ax.bar(x, vals, color=colors, alpha=0.85)
        ax.errorbar(x, vals, yerr=err, fmt='none', ecolor='black', capsize=3, linewidth=1)
        ax.axhline(0,color='black',linewidth=0.8)
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=25, ha='right')
        ax.set_title(title); ax.set_ylabel(ylabel); ax.grid(axis='y', alpha=0.3)
    fig.suptitle("Zero-shot dog signal: delta (unlearned - baseline)")
    fig.text(0.99, 0.01, "Error bars: seed-level 95% bootstrap CI over 5 seed point estimates.", ha="right", va="bottom", fontsize=7, alpha=0.7)
    fig.tight_layout(rect=[0,0.04,1,0.95])
    save_fig(fig, out_dir / "zero_shot_delta")
    bar_compare(df, ["retrieval_R1","retrieval_R5","retrieval_R1_dog","retrieval_R5_dog","retrieval_R1_canid","retrieval_R5_canid","retrieval_R1_other","retrieval_R5_other"], "Retrieval recall by group (0-1)", out_dir / "retrieval_baseline_vs_unlearned", "Recall (0-1)")
    delta_plot(df, ["retrieval_R1","retrieval_R5","retrieval_R1_dog","retrieval_R5_dog","retrieval_R1_canid","retrieval_R5_canid","retrieval_R1_other","retrieval_R5_other"], "Retrieval: delta (unlearned - baseline)", out_dir / "retrieval_delta", "Delta recall (0-1)")
    drift_rank_figure(df, out_dir / "drift_rank_baseline_vs_unlearned", "baseline")
    drift_rank_figure(df, out_dir / "drift_rank_delta", "delta")

    print(f"wrote tables to {table_dir}")
    print(f"wrote figures to {out_dir}")


if __name__ == "__main__":
    main()
