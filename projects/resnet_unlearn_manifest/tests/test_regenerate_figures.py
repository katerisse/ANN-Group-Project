import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts" / "resnet50"))

import regenerate_figures as regen  # noqa: E402
from test_phase2 import _synthetic_report  # noqa: E402


def _write_metrics(root: Path) -> None:
    for sub, _, _ in regen.RUNS:
        report = _synthetic_report()
        report["settings"]["eval_split"] = sub.split("/")[-1]
        path = root / sub / "phase2_metrics.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(report))


def test_regenerates_all_twenty_figures_and_check_passes(tmp_path):
    metrics, out = tmp_path / "metrics", tmp_path / "figures"
    _write_metrics(metrics)
    assert regen.main(["--metrics-root", str(metrics), "--out-root", str(out)]) == 0
    assert len(list(out.rglob("figure*.png"))) == 20
    assert (out / "head_only" / "val_test" / "figure1_per_breed.png").is_file()
    assert (out / "full_backbone" / "val_test" / "figure1_per_breed.png").is_file()
    assert (out / "full_backbone" / "val_tune" / "figure5_heatmaps.png").is_file()
    assert regen.main(["--check", "--metrics-root", str(metrics), "--out-root", str(out)]) == 0


def test_check_fails_when_a_committed_figure_differs(tmp_path):
    metrics, out = tmp_path / "metrics", tmp_path / "figures"
    _write_metrics(metrics)
    regen.main(["--metrics-root", str(metrics), "--out-root", str(out)])
    # Replace one committed figure with a different one (wrong-mode caption/data).
    (out / "full_backbone" / "val_test" / "figure4_dog_mass.png").write_bytes(
        (out / "full_backbone" / "val_test" / "figure1_per_breed.png").read_bytes()
    )
    assert regen.main(["--check", "--metrics-root", str(metrics), "--out-root", str(out)]) == 1


def test_missing_metrics_is_a_clear_error(tmp_path, capsys):
    assert regen.main(["--metrics-root", str(tmp_path / "nope"), "--out-root", str(tmp_path / "o")]) == 2
    assert "Missing metrics files" in capsys.readouterr().err
