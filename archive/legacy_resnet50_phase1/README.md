# Legacy ResNet50 Phase-1 Pipeline (NOT USED)

This folder contains the **pre-pivot "Phase 1" ResNet50 unlearning pipeline
entrypoints/configs**. It is kept only for reference/history.

## Status

- **Not active.** Do not use this code for new experiments.
- **Not maintained.** Paths/imports may not work from this archived location.
- **Legacy / pre-pivot.** This is the earlier Phase-1 ResNet50 experiment
  workflow, archived during repo cleanup (issue #107).

## Superseded by

The current minimal ResNet50 dog-unlearning experiment ("simple" ResNet50),
including `projects/simple_resnet_unlearn/` and the ResNet50 experiment
summary/figures tracked for that experiment.

The from-scratch CNN unlearning project (`src/cnn_unlearning/`,
`scripts/cnn_unlearning/`, `tests/cnn_unlearning/`, etc.) and the CLIP
embeddings experiments (`src/clip_unlearning/`, CLIP scripts/configs/results)
are separate and are **not** part of this archived Phase-1 pipeline.

## Contents (archived as-is)

- `scripts/` — Phase-1 runners/utilities (`run_experiment.py`, `evaluate.py`,
  `build_local_manifest.py`, `audit_images.py`, `verify_weights.py`,
  `download_imagenet.py`, `plot_results.py`)
- `configs/` — Phase-1 configs (`phase1_cpu_proxy.yaml`, `phase1_resnet50.yaml`,
  `phase1_tune.yaml`)
- `tests/` — Phase-1 entrypoint tests for the archived scripts
  (`test_run_experiment.py`, `test_evaluate.py`, `test_plot_results.py`,
  `test_download.py`)

## Note on shared code

`src/unlearning/` and its unit tests were **not** moved because the
from-scratch CNN unlearning project currently imports shared utilities from
`src/unlearning/`. `manifests/phase1_proxy.csv` was also left in place because
the CNN subset tests reference it. Only the Phase-1-specific
entrypoints/configs and their entrypoint tests listed above were archived.
