# ANN Group Project — Machine Unlearning in Animal-Image Classifiers

This project asks whether a trained image classifier can be made to **forget dogs** while
keeping its knowledge of the remaining classes. We study machine unlearning on ImageNet-1k
with three experiment tracks: a projection-only CLIP update, a from-scratch CNN trained with
and without dogs, and ResNet50 GradDiff updates. The repository contains the data
preparation, training, evaluation, result tables, figures, and reports needed to reproduce
the reported results.

The short answer from our runs: unlearning reduces dog recognition, but none of the methods
fully erases dog information. The CLIP projection-only update mainly shifts zero-shot dog
prompt affinity; a fresh linear probe still recovers dog information at near-baseline
levels. The from-scratch CNN reference trained without dogs cannot recognize the held-out
dog classes at all and is slightly better on retained non-dog classes, while the ResNet50
GradDiff runs trade a larger dog-accuracy drop for a small retain loss.

## Dataset

The canonical dataset is **ImageNet-1k / ILSVRC2012**, available from the official
[ImageNet Large Scale Visual Recognition Challenge 2012](https://www.image-net.org/challenges/LSVRC/2012/)
site under its non-commercial research terms. Images, archives, and model weights are never
committed to Git.

The current code expects a local **sorted class-folder** copy:

```text
$IMAGENET_ROOT/
└── <class_name>/*.jpg        # 1,000 class folders, ~14 images per class used per split
```

Set the path for the track you are running:

```bash
export IMAGENET_ROOT="$HOME/datasets/imagenet"          # CNN scripts (--root)
export CLIP_UNLEARN_DATA_ROOT="$HOME/datasets/imagenet" # CLIP configs (overrides configs/data.toml)
```

`Dataset/` in this checkout is an untracked, non-canonical Kaggle Animals-90 download and is
**not** used by the experiments. The older ILSVRC tar/devkit workflow used by Phase 1 is
preserved under `archive/legacy_resnet50_phase1/`.

## Repository layout

```text
.github/ISSUE_TEMPLATE/   issue and pull-request templates
archive/                  legacy Phase 1 ResNet50 code (reference only)
configs/                  CLIP and CNN configuration files
data/                     generated manifests (ignored)
docs/                     release audit and release notes
figures/                  submission figures plus generation notes
manifests/                committed class indices and proxy manifests
projects/                 standalone simple ResNet50 demo
results/                  final tables, figures, and reports by experiment
scripts/                  CLIP and CNN entry points
src/                      package code (CLIP, CNN, shared unlearning utilities)
tests/                    pytest suite
Makefile                  common CLIP commands
requirements.txt          pinned dependencies
AGENTS.md                 issue, branch, review, and reproducibility rules
```

## Install

Use Python 3.12 (the pins were resolved with 3.12.1):

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q
```

`matplotlib` is required for the figure scripts and is pinned in `requirements.txt`.

## Reproduce the results

### CLIP: projection-only NegGrad+ (5 seeds)

The CLIP track uses frozen OpenCLIP `ViT-B-16` features and trains only the image
projection (`visual.proj`). See `results/resnet50-results/docs/resnet_final_report.md` for
the full methodology (the report is the CLIP final report despite its folder name).

```bash
.venv/bin/python scripts/build_imagenet_manifest.py --config configs/data.toml
.venv/bin/python scripts/extract_embeddings.py --data-config configs/data.toml --base-config configs/base.toml

for s in 42 43 44 45 46; do
  .venv/bin/python scripts/train_clip.py \
    --data-config configs/data.toml --base-config configs/base.toml --seed "$s" \
    --output "artifacts/checkpoints/neggrad_seed${s}.pt" \
    --probes "artifacts/checkpoints/frozen_probes_seed${s}.joblib"
  .venv/bin/python scripts/evaluate_clip.py \
    --data-config configs/data.toml --base-config configs/base.toml --seed "$s" \
    --checkpoint "artifacts/checkpoints/neggrad_seed${s}.pt" \
    --probes "artifacts/checkpoints/frozen_probes_seed${s}.joblib" \
    --output "results/clip-results/tables/main_seed${s}.csv"
done

.venv/bin/python scripts/aggregate.py \
  --input-glob 'results/clip-results/tables/main_seed*.csv' \
  --output results/clip-results/tables/main.csv

.venv/bin/python scripts/generate_results.py \
  --aggregate results/clip-results/tables/main.csv \
  --out-dir figures/clip-results \
  --table-dir results/clip-results/tables
```

### From-scratch CNN: with dogs vs dog-excluded reference (3 paired seeds)

The CNN track uses a fixed 100-class subset (25 dog, 5 canid, 70 other classes) and a
4-block, 64×64 CNN. The `--seed` for `build_subset.py` selects the class subset; the
training seeds are the paired seeds. Full settings, per-seed tables, and caveats are in
`results/from-scratch-results/docs/three_seed_results.md`.

```bash
.venv/bin/python scripts/cnn_unlearning/build_subset.py \
  --seed 2026 --manifest data/manifests/imagenet_seed42.csv \
  --out-dir artifacts/cnn_unlearning/subset

for s in 2026 2027 2028; do
  .venv/bin/python scripts/cnn_unlearning/train_baseline.py \
    --seed "$s" --root "$IMAGENET_ROOT" \
    --manifest artifacts/cnn_unlearning/subset/subset_manifest.csv
  .venv/bin/python scripts/cnn_unlearning/train_reference.py \
    --seed "$s" --root "$IMAGENET_ROOT" \
    --manifest artifacts/cnn_unlearning/subset/subset_manifest.csv
  .venv/bin/python scripts/cnn_unlearning/evaluate.py \
    --models "models/cnn_unlearning/baseline_seed${s}/model.keras" \
             "models/cnn_unlearning/dog_seed${s}/model.keras" \
    --manifest artifacts/cnn_unlearning/subset/subset_manifest.csv \
    --index artifacts/cnn_unlearning/subset/subset_class_index.json \
    --root "$IMAGENET_ROOT"
done

.venv/bin/python scripts/cnn_unlearning/plot_three_seed.py
```

### ResNet50 GradDiff: head-only and full-backbone

The ResNet50 runs were executed in Colab and are documented in
`results/resnet50-results/docs/resnet_experiment_summary.md` and
`results/resnet50-results/docs/resnet_experiment.md`. The unlearning, evaluation, and
plotting code is under `projects/resnet_unlearn_manifest/`, and
`scripts/resnet50/regenerate_figures.py` redraws the Phase 2 figures from saved
`phase2_metrics.json` inputs (layout in `results/resnet50-results/metrics/README.md`). The
legacy Phase 1 entry points are archived under `archive/legacy_resnet50_phase1/`. The
committed figures are copied under `figures/resnet50-results/`.

### Figures

All submission figures live under `figures/`, grouped by experiment. See
[`figures/README.md`](figures/README.md) for provenance and regeneration commands.

## Main results

### CLIP (5 seeds)

- Fresh dog-probe AUC is essentially unchanged: **0.9994 → 0.9994**.
- Zero-shot mean P(dog) on dog images falls from **0.9329 to 0.9048** (delta −0.0280,
  95% seed CI [−0.0289, −0.0272]).
- Retain top-1 is stable/slightly higher: **0.7243 → 0.7275**.
- Interpretation: the projection update reduces zero-shot dog affinity but does **not**
  remove linearly recoverable dog information.

![CLIP zero-shot P(dog) by group](figures/clip-results/zero_shot_baseline_vs_unlearned.png)

Full tables: `results/clip-results/tables/`. Full report:
`results/resnet50-results/docs/resnet_final_report.md`.

### From-scratch CNN (3 paired seeds)

- Dog-group top-1 for the dog-excluded reference: **0.00%** in all three seeds (baseline:
  20.96%–22.56%).
- Retained non-dog accuracy: **+2.56 pp** mean paired difference (descriptive 95% interval
  [+1.69, +3.43]).
- Overall top-1 is lower by **3.59 pp** mean because the 25 dog classes are scored as 0%
  for the reference by construction.
- Caveat: the reference also makes more data passes per image under the same step budget;
  the experiment cannot separate that from the effect of excluding dogs.

![CNN test accuracy, baseline vs dog-excluded reference](figures/from-scratch-results/three_seed_accuracy.png)

Full report: `results/from-scratch-results/docs/three_seed_results.md`.

### ResNet50 GradDiff

- Full-backbone update: held-out dog exact top-1 falls from about **89% to 80%**, while
  retained top-1 falls from **90.56% to 89.55%**.
- Head-only update: dog exact top-1 falls from about **89% to 74%** with retained accuracy
  essentially unchanged; this suppresses dog labels at the output layer rather than
  changing backbone features.
- Neither run fully erases dog knowledge.

![ResNet50 per-breed accuracy before and after](figures/resnet50-results/full_backbone/val_test/figure1_per_breed.png)

Full summary: `results/resnet50-results/docs/resnet_experiment_summary.md`.

## Release and contribution workflow

The repository is developed issue-first; see [`AGENTS.md`](AGENTS.md) for the branch,
review, testing, and reproducibility rules. The v1.0 release notes and the release-readiness
audit are in [`docs/release-notes-v1.0.md`](docs/release-notes-v1.0.md) and
[`docs/v1.0-repo-audit.md`](docs/v1.0-repo-audit.md).
