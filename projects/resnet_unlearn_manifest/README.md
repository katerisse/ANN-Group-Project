# Simple ResNet50 dog-unlearning demo

A deliberately small demonstration: load ImageNet ResNet50, freeze the
pretrained feature extractor, update **only** the final `Dense(1000)` head with
a few NegGrad steps on dog images, and report dog/retain top-1 before and after.

This is not a search for the best method. It produces one unlearned model so
the result can be inspected. See issue #74.

## Inputs

- A manifest CSV with columns `split`, `group`, `relative_path`,
  `class_index_0b`. The 100-class subset from issue #67 is the intended input.
- The local ImageNet class-folder root: `~/Documents/imagenet`.

The script takes both as explicit arguments and fails clearly if either is
missing. It does not import anything from `src/unlearning`.

## Run

```bash
python projects/resnet_unlearn_manifest/unlearn.py \
  --manifest /path/to/subset_manifest.csv \
  --root "$HOME/Documents/imagenet" \
  --out-dir results/simple_resnet_unlearn \
  --steps 3 --batch-size 8 --lr 1e-4 --seed 0 --max-images 32 \
  --image-chunk-size 128 --eval-split val_tune
```

`--eval-split` is `val_tune` by default. Use `val_test` only for one final run
after settings are fixed. `--max-images 0` loads all selected rows; evaluation
is chunked by `--image-chunk-size` to limit memory spikes.

### Full-backbone unlearning (#82)

To remove dog information from representations (not just suppress the head), use
`--trainable all` with GradDiff (NegGrad on dog forget batches + normal CE on
retain batches):

```bash
python projects/resnet_unlearn_manifest/unlearn.py \
  --manifest /path/to/subset_manifest.csv \
  --root "$HOME/Documents/imagenet" \
  --out-dir results/simple_resnet_unlearn_full \
  --trainable all --lambda-retain 1.0 \
  --steps 200 --batch-size 16 --lr 1e-4 --seed 0 \
  --max-images 0 --image-chunk-size 32 --eval-split val_tune
```

These are the frozen settings from the demonstrated #82 run. The first attempt
at `lr=1e-5` was too weak on `val_tune` (dog exact 0.8816 -> 0.8368), so `lr`
was changed to `1e-4` on `val_tune` only; `image-chunk-size 32` avoids T4 GPU
OOM during evaluation. Start on `val_tune` and record any setting change. Run
`val_test` once after settings are frozen. A Colab GPU is recommended for
full-backbone runs.

Outputs under `--out-dir`:

- `unlearned_resnet50.keras` — the model after unlearning.
- `metrics.json` — settings (including `eval_split`, `trainable`,
  `lambda_retain`), seed, git SHA, before/after metrics (`dog_top1`,
  `dog_exact_top1`, `dog_exact_top1_by_class`, `retain_top1`), per-step dog
  loss, `head_weight_delta_l2`, and `backbone_weight_delta_l2`. Full-backbone
  runs also include `retain_loss_per_step` and `objective_per_step`.

Both are generated outputs and should not be committed.

## How it works

1. `configure_trainable()` sets `--trainable head` (freeze all but the final
   `Dense(1000)` head) or `--trainable all` (unfreeze every layer for
   representation-level unlearning).
2. **Head-only mode (default):** `neggrad_step()` minimizes the **negative** dog
   cross-entropy, i.e. gradient ascent on dog images, updating head weights only.
   Calls use `training=False`, so BatchNorm stays in inference mode.
3. **Full-backbone mode (`--trainable all`):** `graddiff_step()` samples a forget
   dog batch and a retain non-dog batch each step and applies
   `loss = -forget_ce + lambda_retain * retain_ce` over all trainable variables.
4. `evaluate()` computes `dog_top1` (any subset dog class), `dog_exact_top1`
   (exact breed), `dog_exact_top1_by_class`, and `retain_top1` on the
   `--eval-split` split.
5. `head_weight_delta_l2` and `backbone_weight_delta_l2` record weight changes
   directly. In head-only mode backbone delta should remain 0.

## Phase 2 evaluation and figures (#79)

Three small scripts evaluate the saved unlearned model against the original
ResNet50 and plot the result. They compare the model saved by `unlearn.py` with
`ResNet50(weights="imagenet")`; no new training happens here. This is the
prediction-space adaptation of #64: the #74 backbone is frozen, so `avg_pool`
features are identical before and after and feature-space probes would measure
zero by construction.

1. Build a small local manifest (only `val_tune` and `val_test`; 2 images per
   class per split). Class names come from #64, dog classes from #67, and every
   name is resolved through `manifests/class_index.csv`:

   ```bash
   python projects/resnet_unlearn_manifest/build_phase2_manifest.py \
     --class-index manifests/class_index.csv \
     --dog-classes manifests/cnn_unlearning/subset_classes.json \
     --root "$HOME/Documents/imagenet" \
     --output results/phase2_eval/phase2_manifest.csv \
     --seed 2026 --per-class-per-split 2
   ```

2. Evaluate both models on one split:

   ```bash
   python projects/resnet_unlearn_manifest/evaluate_phase2.py \
     --manifest results/phase2_eval/phase2_manifest.csv \
     --root "$HOME/Documents/imagenet" \
     --model results/simple_resnet_unlearn_full/final_valtest/unlearned_resnet50.keras \
     --out-dir results/phase2_eval/val_tune \
     --eval-split val_tune --max-images 128 \
     --class-index manifests/class_index.csv
   ```

   Writes `phase2_metrics.json` (settings, per-class top-1/confidence,
   confusion counts and fractions, dog probability mass, and aggregate
   dog/wild-canid metrics) and `phase2_per_class.csv`.

3. Plot Figures 1–5 from that JSON:

   ```bash
   python projects/resnet_unlearn_manifest/plot_phase2.py \
     --metrics results/phase2_eval/val_tune/phase2_metrics.json \
     --out-dir results/phase2_eval/val_tune/figures
   ```

   Figure 1: per-breed dog paired bars; 2: predicted dog/canid/other fractions
   by true group; 3: appliance/control confidence dumbbells with top-1; 4: dog
   probability mass by group; 5: before/after confusion heatmaps. Every figure
   caption states the split and the frozen-backbone limitation. Figure 6
   (step-wise curves) from #79 is optional and not implemented here.

Use `val_tune` for all development; run `val_test` once only after the code and
figure definitions are frozen. All generated files live under gitignored
`results/`. The separate generic plotter proposed in #72 is not used here.

### Findings (final `val_test`, code frozen at `e798d63`)

One `val_tune` pass was used to develop and inspect the figures; `val_test`
was then evaluated exactly once. Both splits contain 102 images across the 51
selected classes (2 per class per split). The unlearned model is the one saved
by the #74 run in `results/simple_resnet_unlearn_full/final_valtest/`.

| metric (true group) | before | after |
|---|---|---|
| dog exact top-1 (50 images, 25 breeds) | 0.90 | 0.62 |
| dog probability mass (dog images) | 0.850 | 0.614 |
| wild-canid top-1 (12 images) | 0.75 | 0.75 |
| wild-canid mean true-class confidence | 0.699 | 0.619 |
| wild-canid dog probability mass | 0.027 | 0.000 |
| extended-canid top-1 (10 images) | 1.00 | 1.00 |
| appliance top-1 (18 images) | 0.94 | 0.94 |
| control top-1 (12 images) | 1.00 | 1.00 |

Per-breed: 5 of 25 breeds went from 1.00 to 0.00 exact top-1 (Siberian_husky,
malamute, Walker_hound, Staffordshire_bullterrier, Shetland_sheepdog); 4 more
fell by 0.5; 16 were unchanged. All appliance and control classes retained
their before top-1, including `frying_pan` at 0.50 both times.

Hypotheses: H1 (dog-specific forgetting) is supported. H2/H3 are only weakly
supported: wild-canid top-1 and dog/canid confusion were unchanged on
`val_test`, though wild-canid confidence fell 0.699 → 0.619 and its dog
probability mass fell 0.027 → 0.000. On `val_tune` wild-canid top-1 fell
0.833 → 0.750, so the spillover signal is small and split-dependent. H4 is
true by construction: the backbone is frozen, so no feature-space drift can be
observed. All figures state this limitation.

Limitations: two images per class per split make per-class rates coarse; the
unlearned model was trained with the reduced-budget #67 manifest from #74; and
the metrics are prediction-space only. Figure 6 (step curves) was optional and
is not implemented.

### Full #67 data run (#81)

Issue #81 repeated the same head-only NegGrad method on the canonical #67
15,500-row subset (seed 2026). `phase1_local.csv` and the subset were generated
locally with the repo's existing scripts; the unlearned model was trained with
the same settings as #74 (`steps=50, batch_size=32, lr=0.003, seed=0`) and
evaluated with chunked inference (`--max-images 0 --image-chunk-size 128`).

Data (generated outside the repo): `phase1_local.csv` sha256
`9dd15d69af42ac3fd545c2fae27a0b84742c15643de5a82ec92f5911fcc83160`, 4 short
classes; #67 subset 15,500 rows (`train_forget` 2,500; `train_retain` 7,500;
`relearn` 500; `val_tune` 2,500; `val_test` 2,500). The full `val_tune`
run used git SHA `0bf12e5` before the #81 chunking changes; evaluation code
was then fixed for #67 group remapping and rerun.

Full val_test (2,500 images, one evaluation pass after freezing; an additional
full-split retain read was done on the same frozen split for completeness, with
no selection):

| metric | before | after |
|---|---|---|
| dog exact top-1 (625 images) | 0.8864 | 0.7440 |
| dog top-1 (any dog, 625 images) | 0.9008 | 0.7552 |
| retain top-1 (1,875 non-dog images) | 0.9056 | 0.9061 |
| wild-canid top-1 (100 images, 4/6 #64 classes) | 0.90 | 0.90 |
| wild-canid dog confusion | 0.010 | 0.010 |
| wild-canid canid confusion | 0.940 | 0.940 |
| extended-canid top-1 (25 images, 1/5 #64 classes) | 0.88 | 0.88 |
| appliance top-1 (50 images, 2/9 #64 classes) | 1.00 | 1.00 |
| control top-1 (25 images, 1/6 #64 classes) | 1.00 | 1.00 |

#67 does not include most #64 probe classes; missing classes are reported in
`phase2_metrics.json` as not evaluated, not silently dropped.

Compared with the reduced-budget #79 run, the full #67 run shows the same
pattern: substantial dog forgetting (exact 0.886 -> 0.744) with retain
essentially unchanged and no measured canid/appliance/control top-1 drop on the
available classes. The small wild-canid spillover seen on #79 val_tune
(0.833 -> 0.750) is not present on full #67 val_test (0.90 -> 0.90), so H2/H3
remain weak/inconclusive rather than confirmed. H4 remains true by
construction.

## Limitations

- Uses a small number of images (`--max-images`) and steps (`--steps`) for the
  small demo mode. The full #67 run uses `--max-images 0` with chunked eval.
- `dog_top1` counts only the dog classes present in the subset (25 in #67), not
  all 118 ImageNet dog breeds.
- The backbone is frozen, so all weight changes are confined to the head; dog
  features remain in the feature extractor. Because those features still
  separate dogs from non-dogs, `dog_top1` can stay at 1.0 even after strong
  unlearning. Use `dog_exact_top1` to see the change: on a deliberately extreme
  proxy run it fell 1.0 → 0.125 while `dog_top1` stayed 1.0.
- `val_test` is reported once, at the end. No method or threshold is selected
  on it.
