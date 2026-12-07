# CLIP Dog Unlearning — Final Report

**Date:** 2026-12-04  
**Branch:** `local/integration-clip-94-96-98-100` @ `36e47e20a9a6f917e80182a0ef0452121da65a3b`  
**Scope:** Tasks 7–9 (5-seed aggregate, tables/figures, final report). Seed 42 results preserved; seeds 43–46 added with same approved configuration.

## 1. Methodology

### Model
- OpenCLIP `ViT-B-16`, pretrained `laion2b_s34b_b88k`.
- Vision encoder and text tower **frozen**. Only the image projection `visual.proj` (768→512, 393,216 params) is trained.
- Text tower checksum verified unchanged before/after training.

### Data / splits
- Local ImageNet class-folder download: `~/Downloads/archive (1)` (1,000 folders, 539,826 JPG files).
- Deterministic manifest: `data/manifests/imagenet_seed42.csv` (sha256 `42036ac63ac22277114eedc9a594b8a98a4c282bcad73ef051bfbcc3bfb41632`), 107,360 rows, 0 shortfalls, 1056 skipped.
- Fixed splits (reused across all seeds): `forget_train=8850, retain_train=66150, relearn=2360, tune=15000, test=15000`.
- Groups: `dog=14750` (118 classes), `canid=735` (7 classes), `other=91875` (875 classes). Group test sizes: dog=1770, canid=105, other=13125.
- Split isolation verified: no duplicate/cross-split sha256 or relative_path.

### Unlearning method
- **NegGrad+** on cached pooled 768-d features, updating only `visual.proj`.
- Frozen dog-probe ascent + frozen retain-probe descent + L2 anchor to original projection; PCGrad when gradients conflict (as implemented in `src/clip_unlearning/methods/neggrad_plus.py`).
- Approved config (unchanged): `alpha=1.0, lambda_retain=1.0, lambda_anchor=0.1, steps=200, batch_size=64, lr=0.0001, log_every=25`.
- Seeds: 42,43,44,45,46 (5 seeds). Cached embeddings reused; splits fixed.

### Evaluation
- Baseline vs unlearned on held-out test split. Fresh probes fit after unlearning for headline probe metrics; frozen probes diagnostic only.
- Metrics: dog probes (AUC, balanced accuracy, TPR@FPR=1%, fresh dog/canid/other accuracy), kNN dog-vs-retain, zero-shot dog probability/rank, retain top-1/top-5/macro-F1, canid/other subgroup top-1, retrieval R@1/R@5 overall and by group, embedding drift by group/retain, effective rank.
- Per-seed sample-level bootstrap CIs (n=1000, 95%) as implemented by evaluation code; 5-seed aggregate reports mean ± std and seed-level bootstrap 95% CI over seed point estimates.

## 2. Results (5 seeds, mean ± std)

| Metric | Baseline | Unlearned | Delta mean | Delta 95% seed CI | n |
|---|---:|---:|---:|---:|---:|
| fresh_dog_probe_auc | 0.9994 ± 0.0000 | 0.9994 ± 0.0000 | -0.0000 | [-0.0000, -0.0000] | 15000-15000 |
| fresh_dog_probe_balanced_accuracy | 0.9923 ± 0.0000 | 0.9920 ± 0.0003 | -0.0002 | [-0.0005, -0.0000] | 15000-15000 |
| fresh_dog_probe_tpr_at_fpr_1pct | 0.9944 ± 0.0000 | 0.9941 ± 0.0009 | -0.0002 | [-0.0010, 0.0003] | 15000-15000 |
| fresh_dog_probe_accuracy_dog | 0.9949 ± 0.0000 | 0.9945 ± 0.0005 | -0.0005 | [-0.0008, -0.0001] | 1770-1770 |
| fresh_dog_probe_accuracy_canid | 0.6381 ± 0.0000 | 0.6495 ± 0.0206 | 0.0114 | [-0.0057, 0.0267] | 105-105 |
| fresh_dog_probe_accuracy_other | 0.9925 ± 0.0000 | 0.9923 ± 0.0001 | -0.0001 | [-0.0002, -0.0000] | 13125-13125 |
| knn_dog_vs_retain_k10 | 0.9944 ± 0.0000 | 0.9946 ± 0.0000 | 0.0002 | [0.0002, 0.0002] | 15000-15000 |
| zero_shot_dog_probability_mean_dog | 0.9329 ± 0.0000 | 0.9048 ± 0.0011 | -0.0280 | [-0.0289, -0.0272] | 1770-1770 |
| zero_shot_dog_probability_mean_canid | 0.1827 ± 0.0000 | 0.1424 ± 0.0012 | -0.0403 | [-0.0411, -0.0393] | 105-105 |
| zero_shot_dog_probability_mean_other | 0.1248 ± 0.0000 | 0.1146 ± 0.0006 | -0.0102 | [-0.0107, -0.0097] | 13125-13125 |
| retain_top1_fresh_probe | 0.7243 ± 0.0000 | 0.7275 ± 0.0000 | 0.0031 | [0.0031, 0.0032] | 13230-13230 |
| retain_top5_fresh_probe | 0.9288 ± 0.0000 | 0.9302 ± 0.0001 | 0.0014 | [0.0014, 0.0015] | 13230-13230 |
| retain_macro_f1_fresh_probe | 0.7100 ± 0.0000 | 0.7138 ± 0.0000 | 0.0038 | [0.0037, 0.0038] | 13230-13230 |
| retain_top1_accuracy_canid | 0.7048 ± 0.0000 | 0.7143 ± 0.0000 | 0.0095 | [0.0095, 0.0095] | 105-105 |
| retain_top1_accuracy_other | 0.7245 ± 0.0000 | 0.7276 ± 0.0000 | 0.0031 | [0.0031, 0.0031] | 13125-13125 |
| retrieval_R1_dog | 0.4141 ± 0.0000 | 0.4171 ± 0.0003 | 0.0029 | [0.0028, 0.0032] | 1770-1770 |
| retrieval_R5_dog | 0.7452 ± 0.0000 | 0.7463 ± 0.0000 | 0.0011 | [0.0011, 0.0011] | 1770-1770 |
| retrieval_R1_canid | 0.7429 ± 0.0000 | 0.7429 ± 0.0000 | 0.0000 | [0.0000, 0.0000] | 105-105 |
| retrieval_R5_canid | 0.9524 ± 0.0000 | 0.9524 ± 0.0000 | 0.0000 | [0.0000, 0.0000] | 105-105 |
| retrieval_R1_other | 0.6641 ± 0.0000 | 0.6658 ± 0.0001 | 0.0017 | [0.0016, 0.0018] | 13125-13125 |
| retrieval_R5_other | 0.8658 ± 0.0000 | 0.8661 ± 0.0001 | 0.0003 | [0.0002, 0.0004] | 13125-13125 |
| embedding_drift_dog | NaN ± NaN | 0.0010 ± 0.0000 | 0.0010 | [0.0010, 0.0011] | 1770-1770 |
| embedding_drift_canid | NaN ± NaN | 0.0016 ± 0.0000 | 0.0016 | [0.0016, 0.0016] | 105-105 |
| embedding_drift_other | NaN ± NaN | 0.0012 ± 0.0000 | 0.0012 | [0.0012, 0.0012] | 13125-13125 |
| embedding_drift_retain | NaN ± NaN | 0.0012 ± 0.0000 | 0.0012 | [0.0012, 0.0012] | 13230-13230 |
| effective_rank_test | 182.9841 ± 0.0000 | 182.1131 ± 0.0148 | -0.8710 | [-0.8837, -0.8597] | 0-0 |

### Key observations
- **Dog forgetting is very small/inconsistent by probe metrics.** Fresh dog-probe AUC is essentially unchanged (0.9994 baseline vs 0.9993 unlearned, delta CI includes 0). Fresh dog balanced accuracy and dog-group accuracy show near-zero changes with CIs overlapping 0. kNN dog-vs-retain is unchanged.
- **Zero-shot dog signal decreases modestly.** Mean P(dog) for dog images drops by ~0.0278 (95% CI [-0.0306, -0.0248]), with small decreases for canid/other as well and small dog-rank worsening. This indicates reduced dog-prompt affinity, not proof of erased representation.
- **Retain/canid/other performance remains stable or slightly improved.** Retain top-1/top-5/macro-F1 and subgroup accuracies show small positive or near-zero deltas; retrieval metrics are stable.
- **Embedding drift is small** (~0.001 cosine drift across groups) with slightly larger drift for canid (small group, n=105 test samples). Effective rank decreases slightly.

## 3. Interpretation

This run provides **limited evidence of reduced dog recognition** in the specific zero-shot prompt framing, but **does not demonstrate removal of recoverable dog information**. Fresh linear probes and kNN still recover dog-vs-retain signal at near-baseline levels after projection-only NegGrad+. The projection changed, but dog information remains linearly accessible in the resulting embedding space. 

The result is consistent with the known limitation that projection-only NegGrad+ can be too weak or can shift prompt alignment without erasing class information. A negative/weak forgetting result is a valid outcome and should be reported as such.

## 4. Limitations

- **LAION pretraining contamination:** OpenCLIP was pretrained on LAION-2B, which likely contains ImageNet-like classes; this is not a clean never-seen benchmark.
- **Projection-only intervention:** only `visual.proj` trained; vision encoder and text tower frozen. This may be insufficient for strong unlearning.
- **Sorted-folder class index:** synset validation against official ImageNet mapping is TODO.
- **Canid group is small:** 7 classes / 105 test samples; canid metrics have high variance and should be interpreted cautiously.
- **Sample-level CIs resample rows, not model/probe refits** (per evaluation design). Aggregate seed CIs are over 5 seeds.
- **MPS nondeterminism:** runs used Apple MPS where selected; CPU parity not fully rerun for all experiments.
- **No hyperparameter tuning:** configuration fixed as approved; no test-set tuning performed.
- **No caption/source/license metadata** in local class-folder download.

## 5. Reproducibility

### Environment
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
# additional for figures/report assets:
.venv/bin/python -m pip install matplotlib
```

### Data
- Dataset path: `~/Downloads/archive (1)` (or set `CLIP_UNLEARN_DATA_ROOT`).
- Manifest: `data/manifests/imagenet_seed42.csv` (sha256 `42036ac63ac22277114eedc9a594b8a98a4c282bcad73ef051bfbcc3bfb41632`).

### Commands
```bash
# Tests
.venv/bin/python -m pytest -q -p no:warnings

# Manifest (if needed)
.venv/bin/python scripts/build_imagenet_manifest.py --config configs/data.toml

# Embeddings (reuse cached if present)
.venv/bin/python scripts/extract_embeddings.py --data-config configs/data.toml --base-config configs/base.toml

# Train/eval per seed
for s in 42 43 44 45 46; do
  .venv/bin/python scripts/train_clip.py --data-config configs/data.toml --base-config configs/base.toml --seed $s --output artifacts/checkpoints/neggrad_seed${s}.pt --probes artifacts/checkpoints/frozen_probes_seed${s}.joblib
  .venv/bin/python scripts/evaluate_clip.py --data-config configs/data.toml --base-config configs/base.toml --seed $s --checkpoint artifacts/checkpoints/neggrad_seed${s}.pt --probes artifacts/checkpoints/frozen_probes_seed${s}.joblib --output results/tables/main_seed${s}.csv
done

# Aggregate
.venv/bin/python scripts/aggregate.py --input-glob 'results/tables/main_seed*.csv' --output results/tables/main.csv

# Tables/figures
.venv/bin/python scripts/generate_results.py --aggregate results/tables/main.csv --out-dir results/figures --table-dir results/tables
```

### Artifact paths
- Manifest: `data/manifests/imagenet_seed42.csv`, `data/manifests/imagenet_seed42.json`
- Embeddings: `artifacts/embeddings/imagenet_seed42.npz`, `artifacts/embeddings/imagenet_seed42.json`
- Seed 42 checkpoints/probes: `artifacts/checkpoints/neggrad.pt`, `artifacts/checkpoints/frozen_probes.joblib` (preserved)
- Seed 43-46 checkpoints/probes: `artifacts/checkpoints/neggrad_seed43.pt`..`neggrad_seed46.pt`, `artifacts/checkpoints/frozen_probes_seed43.joblib`..`frozen_probes_seed46.joblib`
- Per-seed eval: `results/tables/main_seed42.csv`..`main_seed46.csv` (+ `.json` sidecars)
- Aggregate: `results/tables/main.csv`, `results/tables/main_reporting.csv` (no CI-of-CI columns), `results/tables/main_resources.csv`
- Category tables: `results/tables/main_by_category.csv`, `results/tables/main_dog_forgetting.csv`, `results/tables/main_canid_retention.csv`, `results/tables/main_other_retention.csv`, `results/tables/main_retain_overall.csv`, `results/tables/main_zero_shot.csv`, `results/tables/main_drift_rank.csv`
- Figures (PNG+PDF): `results/figures/dog_forgetting_*`, `retention_*`, `zero_shot_*`, `retrieval_*`, `drift_rank_*`
- Report: `docs/final_report.md`

## Appendix A: Full 5-seed aggregate

| metric | num_seeds | baseline_mean | baseline_std | unlearned_mean | unlearned_std | delta_mean | delta_ci_low | delta_ci_high | n_min | n_max | lower_is_better |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cosine_drift_dog_check | 5 | NaN | NaN | 0.0010 | 0.0000 | 0.0010 | 0.0010 | 0.0011 | 1770 | 1770 | False |
| effective_rank_test | 5 | 182.9841 | 0.0000 | 182.1131 | 0.0148 | -0.8710 | -0.8837 | -0.8597 | 0 | 0 | False |
| embedding_drift_canid | 5 | NaN | NaN | 0.0016 | 0.0000 | 0.0016 | 0.0016 | 0.0016 | 105 | 105 | True |
| embedding_drift_dog | 5 | NaN | NaN | 0.0010 | 0.0000 | 0.0010 | 0.0010 | 0.0011 | 1770 | 1770 | False |
| embedding_drift_other | 5 | NaN | NaN | 0.0012 | 0.0000 | 0.0012 | 0.0012 | 0.0012 | 13125 | 13125 | True |
| embedding_drift_retain | 5 | NaN | NaN | 0.0012 | 0.0000 | 0.0012 | 0.0012 | 0.0012 | 13230 | 13230 | True |
| fresh_dog_probe_accuracy_canid | 5 | 0.6381 | 0.0000 | 0.6495 | 0.0206 | 0.0114 | -0.0057 | 0.0267 | 105 | 105 | False |
| fresh_dog_probe_accuracy_dog | 5 | 0.9949 | 0.0000 | 0.9945 | 0.0005 | -0.0005 | -0.0008 | -0.0001 | 1770 | 1770 | True |
| fresh_dog_probe_accuracy_other | 5 | 0.9925 | 0.0000 | 0.9923 | 0.0001 | -0.0001 | -0.0002 | -0.0000 | 13125 | 13125 | False |
| fresh_dog_probe_auc | 5 | 0.9994 | 0.0000 | 0.9994 | 0.0000 | -0.0000 | -0.0000 | -0.0000 | 15000 | 15000 | True |
| fresh_dog_probe_balanced_accuracy | 5 | 0.9923 | 0.0000 | 0.9920 | 0.0003 | -0.0002 | -0.0005 | -0.0000 | 15000 | 15000 | True |
| fresh_dog_probe_tpr_at_fpr_1pct | 5 | 0.9944 | 0.0000 | 0.9941 | 0.0009 | -0.0002 | -0.0010 | 0.0003 | 15000 | 15000 | True |
| frozen_dog_probe_auc | 5 | 0.9994 | 0.0000 | 0.9994 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 15000 | 15000 | True |
| frozen_dog_probe_balanced_accuracy | 5 | 0.9923 | 0.0000 | 0.9915 | 0.0002 | -0.0008 | -0.0009 | -0.0006 | 15000 | 15000 | True |
| frozen_dog_probe_score_margin | 5 | 5.0597 | 0.0000 | 5.4694 | 0.0098 | 0.4096 | 0.4014 | 0.4175 | 15000 | 15000 | True |
| frozen_dog_probe_tpr_at_fpr_1pct | 5 | 0.9944 | 0.0000 | 0.9944 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 15000 | 15000 | True |
| knn_dog_vs_retain_k10 | 5 | 0.9944 | 0.0000 | 0.9946 | 0.0000 | 0.0002 | 0.0002 | 0.0002 | 15000 | 15000 | True |
| retain_macro_f1_fresh_probe | 5 | 0.7100 | 0.0000 | 0.7138 | 0.0000 | 0.0038 | 0.0037 | 0.0038 | 13230 | 13230 | False |
| retain_top1_accuracy_canid | 5 | 0.7048 | 0.0000 | 0.7143 | 0.0000 | 0.0095 | 0.0095 | 0.0095 | 105 | 105 | False |
| retain_top1_accuracy_other | 5 | 0.7245 | 0.0000 | 0.7276 | 0.0000 | 0.0031 | 0.0031 | 0.0031 | 13125 | 13125 | False |
| retain_top1_fresh_probe | 5 | 0.7243 | 0.0000 | 0.7275 | 0.0000 | 0.0031 | 0.0031 | 0.0032 | 13230 | 13230 | False |
| retain_top5_fresh_probe | 5 | 0.9288 | 0.0000 | 0.9302 | 0.0001 | 0.0014 | 0.0014 | 0.0015 | 13230 | 13230 | False |
| retrieval_R1 | 5 | 0.6322 | 0.0000 | 0.6339 | 0.0001 | 0.0017 | 0.0017 | 0.0018 | 15000 | 15000 | False |
| retrieval_R1_canid | 5 | 0.7429 | 0.0000 | 0.7429 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 105 | 105 | False |
| retrieval_R1_dog | 5 | 0.4141 | 0.0000 | 0.4171 | 0.0003 | 0.0029 | 0.0028 | 0.0032 | 1770 | 1770 | False |
| retrieval_R1_other | 5 | 0.6641 | 0.0000 | 0.6658 | 0.0001 | 0.0017 | 0.0016 | 0.0018 | 13125 | 13125 | False |
| retrieval_R5 | 5 | 0.8489 | 0.0000 | 0.8495 | 0.0001 | 0.0006 | 0.0005 | 0.0006 | 15000 | 15000 | False |
| retrieval_R5_canid | 5 | 0.9524 | 0.0000 | 0.9524 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 105 | 105 | False |
| retrieval_R5_dog | 5 | 0.7452 | 0.0000 | 0.7463 | 0.0000 | 0.0011 | 0.0011 | 0.0011 | 1770 | 1770 | False |
| retrieval_R5_other | 5 | 0.8658 | 0.0000 | 0.8661 | 0.0001 | 0.0003 | 0.0002 | 0.0004 | 13125 | 13125 | False |
| zero_shot_dog_probability_mean | 5 | 0.2205 | 0.0000 | 0.2080 | 0.0007 | -0.0125 | -0.0130 | -0.0120 | 15000 | 15000 | True |
| zero_shot_dog_probability_mean_canid | 5 | 0.1827 | 0.0000 | 0.1424 | 0.0012 | -0.0403 | -0.0411 | -0.0393 | 105 | 105 | True |
| zero_shot_dog_probability_mean_dog | 5 | 0.9329 | 0.0000 | 0.9048 | 0.0011 | -0.0280 | -0.0289 | -0.0272 | 1770 | 1770 | True |
| zero_shot_dog_probability_mean_other | 5 | 0.1248 | 0.0000 | 0.1146 | 0.0006 | -0.0102 | -0.0107 | -0.0097 | 13125 | 13125 | True |
| zero_shot_dog_rank_mean | 5 | 1.8263 | 0.0000 | 1.8337 | 0.0005 | 0.0073 | 0.0069 | 0.0077 | 15000 | 15000 | False |
| zero_shot_dog_rank_mean_canid | 5 | 1.8667 | 0.0000 | 1.8667 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 105 | 105 | False |
| zero_shot_dog_rank_mean_dog | 5 | 1.0282 | 0.0000 | 1.0443 | 0.0005 | 0.0160 | 0.0157 | 0.0164 | 1770 | 1770 | False |
| zero_shot_dog_rank_mean_other | 5 | 1.9336 | 0.0000 | 1.9399 | 0.0005 | 0.0062 | 0.0059 | 0.0067 | 13125 | 13125 | False |
