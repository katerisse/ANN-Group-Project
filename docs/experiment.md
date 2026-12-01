# CLIP dog unlearning experiment (issue #4)

This document describes the local implementation of issue #4. It is intentionally scoped
to `docs/`: the already-approved `README.md` and `AGENTS.md` are not modified here.

The issue plan uses generic `scripts/train.py` and `scripts/evaluate.py` names. Current
`main` already contains the reviewed Phase 1 evaluator at `scripts/evaluate.py`, so this
experiment uses `scripts/train_clip.py` and `scripts/evaluate_clip.py` instead. CLIP tests
are likewise prefixed `test_clip_*` so they do not replace teammates' test files.

## Configuration

The dataset is the team's ImageNet class-folder download:

```text
~/Downloads/archive (1)/<class_name>/*.jpg
```

For a different machine, set `CLIP_UNLEARN_DATA_ROOT` or edit `configs/data.toml`.
The class index is the **0-based index of sorted folder names**. Exact synset validation
against `LOC_synset_mapping.txt` / devkit `meta.mat` is still `TODO`.

Four normalized-name collisions in the local class-name list are resolved explicitly by
index in the ontology generation step (`crane`, `Cardigan/cardigan`, `maillot`, `tank`),
giving a verified one-to-one mapping between the 1,000 canonical ImageNet labels and the
1,000 local folders.

Group counts follow issue #5 by class **name**, because the numeric ranges in issue #5 are
off by one relative to the local synset ordering:

| Group | Count | Classes |
|---|---:|---|
| dog | 118 | Chihuahua through Mexican hairless |
| canid | 7 | timber wolf through African hunting dog |
| other | 875 | remaining non-dog, non-canid classes |
| retain (canid + other) | 882 | all non-dog classes |

## Install and test

```bash
make setup
make test
```

The pinned environment was created with Python 3.12.1 on macOS arm64.

## Manifest

The full issue #5 budget is enforced by default:

| Split | Images | Notes |
|---|---:|---|
| `forget_train` | 100 x 118 dog classes | dog images used for NegGrad+ ascent |
| `retain_train` | 100 x 882 non-dog classes | canid + other retain images |
| `relearn` | 20 x 118 dog classes | disjoint dog holdout |
| `tune` | 25 x 1000 classes | probe fitting / retrieval gallery |
| `test` | 25 x 1000 classes | held-out evaluation |

```bash
make manifest
```

The manifest records relative path, class index, group, split, SHA-256, pHash, dimensions,
and decode status. Selection is seeded. Exact SHA-256 and pHash near-duplicates
(Hamming <= 4) are assigned to at most one split.

**Known data constraint:** the local copy has only 135 images in
`black_and_tan_coonhound`, so the exact 170 images required for a dog class (100 train +
20 relearn + 25 tune + 25 test) cannot be sampled path-disjointly from this folder.
The builder therefore fails closed by default. Use the explicitly labelled ghost mode
for smoke runs:

```bash
make ghost
```

Ghost mode uses 7 classes and a reduced budget with `--allow-shortfall`; its outputs are
not the headline results.

## Embeddings

```bash
make embed
```

OpenCLIP ViT-B-16 `laion2b_s34b_b88k` is loaded natively. The vision encoder and text
tower are frozen; only `visual.proj` (768 -> 512) is trainable. The transform comes from
OpenCLIP's own `create_model_and_transforms`, with a fixed-batch parity test in
`tests/test_clip_preprocess.py`.

Cached artifacts:

- `artifacts/embeddings/*.npz`: pooled 768-d features and projected 512-d embeddings
- `artifacts/embeddings/*.json`: model/version/checksum/manifest metadata
- `artifacts/checkpoints/*.pt`: trained projection and text-tower checksum
- `artifacts/checkpoints/*_probes.joblib`: frozen diagnostic probes

None of these artifacts is committed.

## Training

```bash
make train
```

NegGrad+ updates only the visual projection using cached pooled features:

- frozen dog-probe ascent
- frozen retain-probe descent
- optional L2 anchor to the original projection
- PCGrad projection when the two gradients conflict

The text tower state SHA-256 is checked before and after training and must be unchanged.

## Evaluation

```bash
make evaluate
make aggregate
```

Run `scripts/evaluate_clip.py --seed <s>` once per seed with output
`results/tables/main_seed<s>.csv`, then aggregate. Headline metrics include:

- frozen dog probe: AUC, balanced accuracy, TPR@FPR=1%
- fresh dog probe refit after unlearning (probe used during training is diagnostic only)
- kNN dog-vs-retain accuracy
- zero-shot dog probability/rank
- retain top-1/top-5/macro-F1 from a fresh retain probe
- retrieval R@1/R@5
- per-group embedding drift and effective rank
- runtime, peak memory, device, and trainable parameter count

Bootstrap CIs are computed from sample-level quantities and from seed-level aggregates.
Figures are `TODO`; the numeric table is the current headline artifact.

## Limitations

- The OpenCLIP checkpoint was pretrained on LAION-2B, which likely contains
  ImageNet-like classes. This is **not** a clean never-seen benchmark.
- The local ImageNet copy has fewer images than full ImageNet-1k, and one dog class is
  below the issue #5 budget.
- The sorted-folder-name class index still needs official synset validation.
- Projection-only NegGrad+ may be too weak; a negative result is a valid result.
- MPS can be nondeterministic. CPU parity tests and multi-seed variance are required.
- No captions, source URLs, or license metadata exist in the local class-folder download;
  these are recorded as `TODO`.

## Repository boundary

This work does not modify `README.md`, `AGENTS.md`, issue templates, datasets, or any
teammate's branch/PR. No PR is opened until the user explicitly approves the local code.
