from pathlib import Path

import pytest

from clip_unlearning.classes import build_class_index, discover_folders, group_counts
from clip_unlearning.errors import DataError


def test_discover_and_build_index(tmp_path: Path) -> None:
    for folder in ("tench", "chihuahua", "timber_wolf"):
        (tmp_path / folder).mkdir()
    folders = discover_folders(tmp_path)
    assert folders == ["chihuahua", "tench", "timber_wolf"]

    classes = build_class_index(tmp_path, expected_classes=3, validate_ontology=False)
    assert [info.class_idx for info in classes] == [0, 1, 2]
    assert [info.folder for info in classes] == folders
    assert [info.group for info in classes] == ["dog", "other", "canid"]
    assert [info.is_retain for info in classes] == [False, True, True]
    assert group_counts(classes) == {"dog": 1, "canid": 1, "other": 1}


def test_build_index_rejects_missing_root(tmp_path: Path) -> None:
    with pytest.raises(DataError):
        build_class_index(tmp_path / "missing", expected_classes=1, validate_ontology=False)
