"""Class index derived from sorted ImageNet folder names."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .errors import DataError
from .ontology import assert_ontology, group_for_folder, is_retain_folder


@dataclass(frozen=True)
class ClassInfo:
    class_idx: int          # 0-based index in sorted folder-name order
    folder: str
    group: str              # dog | canid | other
    is_retain: bool         # True for canid and other

    def as_dict(self) -> dict[str, object]:
        return {
            "class_idx": self.class_idx,
            "folder": self.folder,
            "group": self.group,
            "is_retain": self.is_retain,
        }


def discover_folders(root: str | Path) -> list[str]:
    """Return sorted class folder names under an ImageNet-style root."""
    root = Path(root).expanduser()
    if not root.is_dir():
        raise DataError(f"ImageNet root does not exist or is not a directory: {root}")
    folders = sorted(path.name for path in root.iterdir() if path.is_dir())
    if not folders:
        raise DataError(f"No class folders found under {root}")
    return folders


def build_class_index(
    root: str | Path,
    *,
    expected_classes: int = 1000,
    validate_ontology: bool = True,
) -> tuple[ClassInfo, ...]:
    """Build the sorted-folder-name class index used by every split/metric."""
    folders = discover_folders(root)
    if validate_ontology:
        assert_ontology(folders)
    elif len(folders) != expected_classes:
        raise DataError(f"Expected {expected_classes} class folders, found {len(folders)}")

    return tuple(
        ClassInfo(
            class_idx=idx,
            folder=folder,
            group=group_for_folder(folder),
            is_retain=is_retain_folder(folder),
        )
        for idx, folder in enumerate(folders)
    )


def group_counts(classes: tuple[ClassInfo, ...] | list[ClassInfo]) -> dict[str, int]:
    counts = {"dog": 0, "canid": 0, "other": 0}
    for info in classes:
        counts[info.group] += 1
    return counts
