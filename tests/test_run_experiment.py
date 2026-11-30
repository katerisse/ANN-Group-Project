import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

from unlearning.classes import Group, load_class_index
from unlearning.data.tfdata import Purpose
from unlearning.splits import Split

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import run_experiment  # noqa: E402
from run_experiment import (  # noqa: E402
    build_datasets,
    eval_split,
    finalize_logits,
    prune_checkpoints,
)


def test_phase1_config_is_complete():
    config = yaml.safe_load((REPO / "configs/phase1_resnet50.yaml").read_text())

    assert set(config["methods"]) == {
        "original",
        "mask",
        "head_only",
        "retain_only",
        "neggrad",
        "scrub",
    }
    assert len(config["seeds"]) >= 3
    assert config["dataset"]["manifest"].startswith("manifests/")
    assert config["max_batches"] == 0
    assert config["keep_checkpoints"] is False


def test_tune_config_only_changes_selection_cost():
    base = yaml.safe_load((REPO / "configs/phase1_resnet50.yaml").read_text())
    tune = yaml.safe_load((REPO / "configs/phase1_tune.yaml").read_text())

    # One seed and a sparse curve keep method selection cheap.
    assert tune["seeds"] == [2026]
    assert tune["eval_every"] == 100
    assert tune["results_dir"] != base["results_dir"]
    assert tune["keep_checkpoints"] is False

    # Everything that affects training or measurement must stay identical,
    # otherwise the tuning sweep is not comparable to the final run.
    allowed = {"seeds", "eval_every", "results_dir", "keep_checkpoints"}
    differing = {
        key
        for key in set(base) | set(tune)
        if key not in allowed and base.get(key) != tune.get(key)
    }
    assert differing == set()


def test_finalize_logits_masks_only_the_mask_method():
    index = load_class_index()
    logits = np.ones((2, 1000))

    masked = finalize_logits("mask", logits, index)

    assert (masked[:, index.indices(Group.DOG)] == -1e9).all()
    assert np.array_equal(finalize_logits("scrub", logits, index), logits)


def test_run_experiment_help_lists_proxy_controls():
    result = subprocess.run(
        [sys.executable, "scripts/run_experiment.py", "--help"],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    for flag in (
        "--config",
        "--steps",
        "--max-batches",
        "--methods",
        "--seeds",
        "--tune-only",
        "--keep-checkpoints",
    ):
        assert flag in result.stdout


def _record_split_requests(monkeypatch):
    requests = []

    class FakeDataset:
        def concatenate(self, other):
            return self

    def fake_dataset(manifest, root, split, purpose, batch_size, max_batches, group=None):
        requests.append((split, purpose, group))
        return FakeDataset()

    monkeypatch.setattr(run_experiment, "_dataset", fake_dataset)
    return requests


def test_tune_only_datasets_never_request_val_test(monkeypatch):
    requests = _record_split_requests(monkeypatch)

    datasets = build_datasets(Path("manifest.csv"), Path("/tmp"), 8, 0, True)

    assert set(datasets) == {"forget", "retain", "tune"}
    assert requests
    assert all(split != Split.VAL_TEST for split, _, _ in requests)
    assert all(purpose != Purpose.EVAL for _, purpose, _ in requests)


def test_full_datasets_request_val_test(monkeypatch):
    requests = _record_split_requests(monkeypatch)

    datasets = build_datasets(Path("manifest.csv"), Path("/tmp"), 8, 0, False)

    assert set(datasets) == {
        "forget",
        "retain",
        "tune",
        "test",
        "forget_test",
        "retain_test",
    }
    assert any(split == Split.VAL_TEST for split, _, _ in requests)
    assert any(purpose == Purpose.EVAL for _, purpose, _ in requests)


def test_eval_split_matches_mode():
    assert eval_split(True) == Split.VAL_TUNE.value
    assert eval_split(False) == Split.VAL_TEST.value


def _fake_run_dir(tmp_path):
    (tmp_path / "final_run.keras").write_bytes(b"weights")
    (tmp_path / "best_retain_run.keras").write_bytes(b"weights")
    (tmp_path / "run.json").write_text("{}")
    return tmp_path


def test_prune_checkpoints_keeps_files_when_asked(tmp_path):
    run_dir = _fake_run_dir(tmp_path)

    kept = prune_checkpoints(run_dir, keep=True)

    assert [path.name for path in kept] == [
        "best_retain_run.keras",
        "final_run.keras",
    ]
    assert all(path.exists() for path in kept)
    assert (run_dir / "run.json").exists()


def test_prune_checkpoints_deletes_only_keras_files(tmp_path):
    run_dir = _fake_run_dir(tmp_path)

    kept = prune_checkpoints(run_dir, keep=False)

    assert kept == []
    assert not list(run_dir.glob("*.keras"))
    assert (run_dir / "run.json").exists()


def _run_main_with_fakes(monkeypatch, tmp_path, config_path, extra_args):
    """Call main() with the heavy TF work replaced by cheap fakes."""
    runs = []

    def fake_train_method(model, forget_ds, retain_ds, tune_ds, config, index,
                          teacher=None, out_dir=None):
        out_dir.mkdir(parents=True, exist_ok=True)
        saved = out_dir / f"final_{config.method}_s{config.seed}.keras"
        saved.write_bytes(b"weights")
        runs.append(saved)
        return model, [{"step": 0}]

    class FakeDataset:
        def concatenate(self, other):
            return self

    monkeypatch.setattr(run_experiment, "get_root", lambda value: Path(value))
    monkeypatch.setattr(run_experiment, "load_manifest", lambda path: [])
    monkeypatch.setattr(run_experiment, "set_seed", lambda seed: None)
    monkeypatch.setattr(run_experiment, "load_resnet50", lambda: object())
    monkeypatch.setattr(
        run_experiment, "build_datasets",
        lambda *args, **kwargs: {
            "forget": FakeDataset(), "retain": FakeDataset(), "tune": FakeDataset()
        },
    )
    monkeypatch.setattr(
        run_experiment, "collect_logits",
        lambda model, dataset: (np.zeros((2, 1000)), np.array([0, 1])),
    )
    monkeypatch.setattr(run_experiment, "train_method", fake_train_method)
    monkeypatch.setattr(run_experiment, "evaluate", lambda *args, **kwargs: {"forget_top1": 0.0})

    argv = [
        "run_experiment.py",
        "--config", str(config_path),
        "--output", str(tmp_path / "out"),
        "--tune-only",
        "--methods", "scrub",
        "--seeds", "2026",
        *extra_args,
    ]
    monkeypatch.setattr(sys, "argv", argv)
    run_experiment.main()
    return runs


def test_keep_checkpoints_flag_preserves_weights(monkeypatch, tmp_path):
    config = yaml.safe_load((REPO / "configs/phase1_tune.yaml").read_text())
    config["dataset"] = dict(config["dataset"])
    config["dataset"]["root"] = str(tmp_path)
    config_path = tmp_path / "tune.yaml"
    config_path.write_text(yaml.safe_dump(config))

    runs = _run_main_with_fakes(monkeypatch, tmp_path, config_path, ["--keep-checkpoints"])

    assert runs and runs[0].exists()
    record = json.loads((tmp_path / "out/tune/scrub_s2026/run.json").read_text())
    assert record["checkpoints"] == ["tune/scrub_s2026/final_scrub_s2026.keras"]
    assert record["eval_split"] == "val_tune"


def test_checkpoints_are_deleted_without_the_flag(monkeypatch, tmp_path):
    config = yaml.safe_load((REPO / "configs/phase1_tune.yaml").read_text())
    config["dataset"] = dict(config["dataset"])
    config["dataset"]["root"] = str(tmp_path)
    config_path = tmp_path / "tune.yaml"
    config_path.write_text(yaml.safe_dump(config))

    runs = _run_main_with_fakes(monkeypatch, tmp_path, config_path, [])

    assert runs and not runs[0].exists()
    record = json.loads((tmp_path / "out/tune/scrub_s2026/run.json").read_text())
    assert record["checkpoints"] == []

