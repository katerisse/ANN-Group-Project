# v1.0 Release Notes

Released 2026-12-07. This is the submitted state of the Artificial Neural Networks final
project on machine unlearning.

## What the project does

The project tests whether an image classifier can be made to forget dog classes while
retaining the rest, using ImageNet-1k. Three tracks are included:

- **CLIP:** frozen OpenCLIP `ViT-B-16` features with a projection-only NegGrad+ update,
  trained and evaluated across five seeds.
- **From-scratch CNN:** a 4-block 64×64 CNN trained on a fixed 100-class subset, comparing a
  baseline that includes dogs with a reference that excludes dog classes, across three
  paired seeds.
- **ResNet50 GradDiff:** head-only and full-backbone unlearning runs, with Phase 2 figures
  and plain-language reports.

The main result is that every method reduces dog recognition, but none fully erases dog
information. The CLIP projection update shifts zero-shot dog affinity while fresh probes
still recover dog information; the dog-excluded CNN cannot recognize held-out dog classes;
the ResNet50 updates trade a larger dog-accuracy drop for a small retain loss.

## What this release delivers

- Reproducible CLIP, CNN, and ResNet50 unlearning, evaluation, and figure code under `src/`,
  `scripts/`, and `projects/`, with tests under `tests/`.
- Pinned dependencies in `requirements.txt`.
- Final result tables and reports under `results/`, including five-seed CLIP aggregates and
  three-seed from-scratch CNN results.
- All 41 submission figures under top-level `figures/`, with provenance and regeneration
  commands in `figures/README.md`.
- A v1.0 README entry point with the dataset link, setup, per-track reproduction commands,
  and a summary of the main results.
- Issue and pull-request templates that capture the course rubric fields, plus updated
  agent rules in `AGENTS.md`.
- A release-readiness audit in `docs/v1.0-repo-audit.md`.

## Known limitations

- Projection-only CLIP unlearning reduces zero-shot dog affinity but leaves dog information
  recoverable by fresh probes and kNN.
- The from-scratch CNN results use a 100-class, 64×64 subset and show strong overfitting;
  the reference also makes more data passes per image under the fixed step budget.
- The head-only and full-backbone ResNet50 runs are not a clean single-variable comparison.
- Regenerating the ResNet50 head-only figures requires the four saved `phase2_metrics.json`
  inputs, which are not committed; the full-backbone figures were re-verified against the
  committed metrics.
- The local ImageNet copy's exact download source and license are not recorded (the official
  ImageNet terms are linked from the README).

## Reproduce

Follow [`README.md`](../README.md) and [`figures/README.md`](../figures/README.md).
