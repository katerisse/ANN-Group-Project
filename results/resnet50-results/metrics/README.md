# ResNet50 Phase 2 metrics (inputs for the figures)

`scripts/resnet50/regenerate_figures.py` redraws the committed Phase 2 figures from these
files; it needs no GPU, model, or dataset.

Expected layout (**these files are copied in from the saved Colab runs and must be added
before the figures can be regenerated**):

```
metrics/
  full_backbone/val_tune/phase2_metrics.json
  full_backbone/val_test/phase2_metrics.json
  head_only/val_tune/phase2_metrics.json
  head_only/val_test/phase2_metrics.json
```

| File | Where it came from |
| --- | --- |
| `full_backbone/<split>/phase2_metrics.json` | `final_experiment_results/full67_full_backbone_results/<split>_phase2/phase2_metrics.json` (written by `evaluate_phase2.py`; run recorded at git SHA `78ed17d4aff434943cf5defd4d3cc365a697f64e`) |
| `head_only/<split>/phase2_metrics.json` | the head-only (#74) run's `phase2_metrics.json` for the same split |

The `settings.git_sha` field inside each file records the code version that produced it.
Optionally also commit each run's small `metrics.json` (the source of the accuracy tables
in `docs/resnet_experiment_summary.md`) next to its `phase2_metrics.json`.

Do not commit models (`*.keras`), manifests, or images; only these small JSON files.
