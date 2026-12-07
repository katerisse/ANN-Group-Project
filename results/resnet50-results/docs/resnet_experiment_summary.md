# Simplified experiment summary: dog unlearning in an animal-image classifier

This page explains the unlearning experiments in plain language. It is written for someone who has taken an introductory machine learning course. The numbers below were read from saved run files from the original Colab runs (listed in section 7; the large files are not tracked in git). The full-backbone run is reproduced by `projects/simple_resnet_unlearn/full67_full_backbone_colab.ipynb`, and the figures are redrawn from the committed `results/resnet50-results/metrics/*/*/phase2_metrics.json` files by `scripts/resnet50/regenerate_figures.py` (see `figures/README.md`).

## Short version

Two versions of the same idea were tested.

- **Head-only update:** only the final classifier layer was allowed to change. Dog-breed accuracy fell from about **89% to 74%** on held-out data, while retained accuracy stayed at about **91%**.
- **Full-backbone update:** many more layers were allowed to change. Dog-breed accuracy fell from about **89% to 80%**, while retained accuracy fell from **90.56% to 89.55%**.

The head-only update produced a larger accuracy drop, but it only rewrites the final decision layer. The full-backbone update changed the network’s internal features as well, which is closer to true representation-level forgetting, at the cost of a small retain loss. Neither run fully erased dog knowledge.

## 1. Background

A normal image classifier learns many visual categories at once. In this project, the starting classifier can recognize dog breeds and many non-dog classes. We want to test **machine unlearning**: can we make the model worse at recognizing dogs while keeping its ability to recognize other animals and objects?

This is harder than simply retraining without dogs. Retraining from scratch would be expensive, and it would not tell us whether the model still secretly contains dog information. Here we instead start from an already trained ResNet50 model and update it so that it performs worse on dog images. This is called an **unlearning update**.

We compare two versions of that update:

- **Head-only:** freeze the ResNet50 backbone and change only the final `Dense(1000)` classifier layer.
- **Full-backbone:** allow the backbone and the final layer to change.

The saved main run is named `full67` and uses:

- **Dog classes:** 26 ImageNet dog breeds.
- **Retain classes:** the other classes used by this experiment, including wolves, other canids, and non-animal control classes.
- **Goal:** lower dog accuracy a lot, while changing non-dog accuracy as little as possible.

## 2. Method and parameter choices

The experiment uses **GradDiff**, a gradient-difference method. In simple terms, it uses two training signals at the same time:

1. Make the loss on dog images go the “wrong” way, so the model becomes worse at dogs.
2. Keep the loss on retained images low, so the model does not forget everything else.

The parameter `lambda_retain = 1.0` controls how strongly the second signal is applied. A value of 1.0 means retention is treated as equally important in the objective used here.

The saved main run used these settings:

| Setting | Value | Why it was used |
|---|---:|---|
| Model | ResNet50 | A familiar image classifier for introductory ML; large enough to be meaningful but practical to fine-tune. |
| Trainable parts | Full backbone (`trainable: all`) | This tests whether changing many parts of the network can remove dog information. |
| Steps | 200 | A short update budget: enough to see an effect without fully retraining the model. |
| Batch size | 16 | Keeps memory use manageable during training. |
| Learning rate | 0.0001 | A small step size to avoid destroying the model’s general knowledge. |
| Seed | 0 | Makes the run reproducible. |
| `lambda_retain` | 1.0 | Balances forgetting dogs against preserving retained classes. |
| Evaluation splits | `val_tune`, `val_test` | `val_tune` is used for checks; `val_test` is the held-out final check. |
| Device | Colab Tesla T4 | The recorded hardware for the run. |
| Git SHA | `78ed17d4aff434943cf5defd4d3cc365a697f64e` | Identifies the exact code version. |

A smaller side run used `lambda_retain = 0.5` on `val_tune`, but the main reported result is the `lambda_retain = 1.0` run, because it has both tuning and held-out test results.

### Head-only comparison run

The head-only run uses the same starting ResNet50 but a different update budget:

| Setting | Head-only run | Full-backbone run |
|---|---:|---:|
| Trainable parts | Final `Dense(1000)` head only | Full backbone + head |
| Method | NegGrad | GradDiff |
| Steps | 50 | 200 |
| Batch size | 32 | 16 |
| Learning rate | 0.003 | 0.0001 |
| Seed | 0 | 0 |
| Retain weight | none (NegGrad only) | `lambda_retain = 1.0` |

The head-only run used a much larger learning rate, fewer steps, and no retain term. That means the two runs are **not** a clean single-variable comparison. We can describe how they behaved, but we cannot say the difference is caused only by which layers were trainable.

## 3. Metrics

The experiment reports several numbers. The most important ones are:

- **dog exact top-1 accuracy:** how often a dog image is correctly classified as its exact breed. Lower is better for forgetting.
- **dog any top-1 accuracy:** how often a dog image is still predicted as any dog breed. Lower means the model is less likely to treat the image as a dog.
- **retain top-1 accuracy:** accuracy on non-dog retained classes. Higher, or at least stable, is better.
- **dog probability mass:** how much of the model’s confidence is placed on dog breeds. For dog images this should drop. For wolves or other control classes, it should stay low.
- **confusion fractions:** how often dog images are predicted as dog, canid, or other classes. This helps show where forgotten dog images go.
- **weight change:** `head_weight_delta_l2` and `backbone_weight_delta_l2` measure how much the classifier head and backbone changed.

## 4. Results

### Main run: `lambda_retain = 1.0`

| Split | Metric | Before unlearning | After unlearning | Change |
|---|---|---:|---:|---:|
| `val_tune` | dog exact top-1 | 88.16% | 78.72% | −9.44 points |
| `val_tune` | dog any top-1 | 90.56% | 80.48% | −10.08 points |
| `val_tune` | retain top-1 | 91.04% | 90.29% | −0.75 points |
| `val_test` | dog exact top-1 | 88.64% | 79.52% | −9.12 points |
| `val_test` | dog any top-1 | 90.08% | 80.64% | −9.44 points |
| `val_test` | retain top-1 | 90.56% | 89.55% | −1.01 points |

The held-out `val_test` result is the most important: the model became about **9 percentage points worse** at exact dog-breed recognition, while retained-class accuracy dropped by only about **1 percentage point**.

### Side run: `lambda_retain = 0.5`, `val_tune` only

| Split | Metric | Before | After | Change |
|---|---|---:|---:|---:|
| `val_tune` | dog exact top-1 | 88.16% | 78.88% | −9.28 points |
| `val_tune` | dog any top-1 | 90.56% | 80.64% | −9.92 points |
| `val_tune` | retain top-1 | 91.04% | 90.24% | −0.80 points |

This is close to the `lambda_retain = 1.0` result. Because there is no held-out test result for this side run, we should not claim it is better.

### Comparison run: head-only

| Split | Metric | Before | After | Change |
|---|---|---:|---:|---:|
| `val_tune` | dog exact top-1 | 88.16% | 72.32% | −15.84 points |
| `val_tune` | dog any top-1 | 90.56% | 73.92% | −16.64 points |
| `val_tune` | retain top-1 | 91.04% | 91.04% | 0.00 points |
| `val_test` | dog exact top-1 | 88.64% | 74.40% | −14.24 points |
| `val_test` | dog any top-1 | 90.08% | 75.52% | −14.56 points |
| `val_test` | retain top-1 | 90.56% | 90.61% | +0.05 points |

The head-only update produced a **larger** dog-accuracy drop than the full-backbone update and left retained accuracy essentially unchanged. It also changed only the final classifier weights: the head weight change was much larger, while the backbone stayed frozen by construction.

That does not necessarily mean it forgot more. Changing only the last layer can suppress dog labels without removing dog information from the backbone’s internal features. A later probe could still recover that information. This is why the full-backbone result is the stronger evidence of representation-level change, even though its accuracy drop is smaller.

## 5. Graphs

The graphs are stored in this repository so the summary can be read without opening outside files, and can be regenerated from the committed phase-2 metrics with `scripts/resnet50/regenerate_figures.py`. Each experiment has the same five figure types.

How to read them:

- **Per-breed figure:** compares each dog breed before and after unlearning. Big downward bars mean stronger forgetting for that breed.
- **Confusion figure:** shows whether dog images are still predicted as dogs, as other canids, or as unrelated classes.
- **Retention figure:** shows how non-dog classes changed. Small changes are good.
- **Dog probability mass:** shows how much confidence the model places on dog classes. For dog images, lower is better; for non-dog groups, it should stay low.
- **Heatmaps:** give a compact view of class-by-class changes.

### Full-backbone: held-out `val_test` figures

![Per-breed accuracy before and after on val_test](figures/val_test/figure1_per_breed.png)

![Confusion before and after on val_test](figures/val_test/figure2_confusion.png)

![Retention by class on val_test](figures/val_test/figure3_retention.png)

![Dog probability mass on val_test](figures/val_test/figure4_dog_mass.png)

![Heatmaps on val_test](figures/val_test/figure5_heatmaps.png)

### Full-backbone: tuning `val_tune` figures

![Per-breed accuracy before and after on val_tune](figures/val_tune/figure1_per_breed.png)

![Confusion before and after on val_tune](figures/val_tune/figure2_confusion.png)

![Retention by class on val_tune](figures/val_tune/figure3_retention.png)

![Dog probability mass on val_tune](figures/val_tune/figure4_dog_mass.png)

![Heatmaps on val_tune](figures/val_tune/figure5_heatmaps.png)

### Head-only: held-out `val_test` figures

![Per-breed accuracy before and after, head-only, val_test](figures/head_only/val_test/figure1_per_breed.png)

![Confusion before and after, head-only, val_test](figures/head_only/val_test/figure2_confusion.png)

![Retention by class, head-only, val_test](figures/head_only/val_test/figure3_retention.png)

![Dog probability mass, head-only, val_test](figures/head_only/val_test/figure4_dog_mass.png)

![Heatmaps, head-only, val_test](figures/head_only/val_test/figure5_heatmaps.png)

### Head-only: tuning `val_tune` figures

![Per-breed accuracy before and after, head-only, val_tune](figures/head_only/val_tune/figure1_per_breed.png)

![Confusion before and after, head-only, val_tune](figures/head_only/val_tune/figure2_confusion.png)

![Retention by class, head-only, val_tune](figures/head_only/val_tune/figure3_retention.png)

![Dog probability mass, head-only, val_tune](figures/head_only/val_tune/figure4_dog_mass.png)

![Heatmaps, head-only, val_tune](figures/head_only/val_tune/figure5_heatmaps.png)

## 6. Brief discussion

The two runs tell the same overall story with different tradeoffs. Both reduced dog recognition while leaving retained classes close to where they started.

The head-only run dropped held-out dog-breed accuracy by **14.24 points** and left retained accuracy unchanged. Because it only edits the final layer, this is best described as **prediction-level suppression**: the backbone can still represent dog features, but the final classifier has stopped using them for dog labels.

The full-backbone run dropped held-out dog-breed accuracy by **9.12 points** while costing **1.01 points** of retained accuracy. It changed the internal features, so it is better evidence that dog information itself was altered. The smaller accuracy drop may be because the retain term and the small learning rate protect useful features.

Neither result is complete forgetting. After the full-backbone update, the model still predicts some dog breed for about **80%** of dog images. The head-only model pushes that measure lower, to **75.52%**, but again only at the output layer.

Also, only one seed was run for each experiment, and the two experiments used different hyperparameters. We should not claim statistical certainty or a clean causal comparison.

### Limitations

- Only one seed (`seed = 0`) was run for each experiment.
- The full-backbone run changes many layers at once, so it does not isolate which layer stores dog information.
- The head-only and full-backbone runs used different steps, batch sizes, learning rates, and retain terms, so they are not a controlled comparison.
- The head-only run changes only the output layer, so its accuracy drop does not prove that dog information was removed from the backbone features.
- The saved evaluation is prediction-space only; this summary does not include a fresh linear probe or embedding-drift analysis on the unlearned models.
- The retained classes in this analysis are a selected subset, not all possible non-dog classes.
- Some proposed classes in the phase-2 configuration were missing from the available data, so the class coverage is not perfect.

## 7. Source files

The numbers in this summary were read from these saved files from the original Colab runs. They are outside this repository (the models and run folders are large); the `phase2_metrics.json` files that feed the figures are committed under `results/resnet50-results/metrics/`:

- `final_experiment_results/full67_full_backbone_results/run_notes.md`
- `final_experiment_results/full67_full_backbone_results/val_tune/metrics.json`
- `final_experiment_results/full67_full_backbone_results/val_test/metrics.json`
- `final_experiment_results/full67_full_backbone_results/lambda05/run_notes.md`
- `final_experiment_results/full67_full_backbone_results/val_tune_phase2/phase2_metrics.json`
- `final_experiment_results/full67_full_backbone_results/val_test_phase2/phase2_metrics.json`
- `final_experiment_results/full67_full_backbone_results/*/phase2/figures/*.png`
- `pr-full67-simple-resnet.md` (head-only settings, metrics, and figure provenance)
- `phase2_figures/val_tune/*.png` and `phase2_figures/val_test/*.png` (head-only figures)
- `phase2_figures/full67_val_tune/*.png` and `phase2_figures/full67_val_test/*.png` (full-67 figures)
