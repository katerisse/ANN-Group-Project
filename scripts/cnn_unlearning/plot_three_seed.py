import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEDS = [2026, 2027, 2028]
KEYS = ["overall_top1", "retained_non_dog_micro_top1", "dog_group_top1", "canid_accuracy"]
LABELS = ["Overall\n(100 classes)", "Retained\n(75 non-dog)", "Dog-group\n(25 breeds)", "Canid\n(5 classes)"]
OUT = "results/from-scratch-results/figures/three_seed_accuracy.png"

vals = {"baseline": [], "reference": []}
for s in SEEDS:
    path = f"artifacts/cnn_unlearning/eval/summary_baseline_seed{s}_reference_seed{s}.json"
    m = json.load(open(path))["models"]
    vals["baseline"].append([m[f"baseline_seed{s}"][k] * 100 for k in KEYS])
    vals["reference"].append([m[f"reference_seed{s}"][k] * 100 for k in KEYS])

x = np.arange(len(KEYS))
width = 0.38
fig, ax = plt.subplots(figsize=(8, 4.5))
for i, (arm, label) in enumerate([("baseline", "Baseline (with dogs)"),
                                  ("reference", "Reference (without dogs)")]):
    data = np.array(vals[arm])
    pos = x + (i - 0.5) * width
    ax.bar(pos, data.mean(axis=0), width, label=label)
    for row in data:
        ax.scatter(pos, row, color="black", s=12, zorder=3)

ax.set_xticks(x)
ax.set_xticklabels(LABELS)
ax.set_ylabel("Test accuracy (%)")
ax.set_title("Baseline vs dog-excluded reference (bars: mean of 3 seeds; dots: each seed)")
ax.legend()
ax.set_ylim(0, 50)
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=200)
print(f"Saved {OUT}")
