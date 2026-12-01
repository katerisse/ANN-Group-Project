from clip_unlearning.ontology import (
    CANID_FOLDERS,
    DOG_FOLDERS,
    ISSUE5_COUNTS,
    assert_ontology,
    group_for_folder,
    is_retain_folder,
)


def test_issue5_counts() -> None:
    assert len(DOG_FOLDERS) == 118
    assert len(CANID_FOLDERS) == 7
    assert ISSUE5_COUNTS["other"] == 875
    assert ISSUE5_COUNTS["retain"] == 882
    assert not set(DOG_FOLDERS) & set(CANID_FOLDERS)


def test_named_boundaries() -> None:
    assert "chihuahua" in DOG_FOLDERS
    assert "mexican_hairless" in DOG_FOLDERS
    assert "cardigan_welsh_corgi" in DOG_FOLDERS
    assert "sea_lion" not in DOG_FOLDERS
    assert "timber_wolf" in CANID_FOLDERS
    assert "african_hunting_dog" in CANID_FOLDERS


def test_group_and_retain_helpers() -> None:
    assert group_for_folder("chihuahua") == "dog"
    assert group_for_folder("timber_wolf") == "canid"
    assert group_for_folder("tench") == "other"
    assert not is_retain_folder("chihuahua")
    assert is_retain_folder("timber_wolf")
    assert is_retain_folder("tench")


def test_assert_ontology_counts() -> None:
    folders = list(DOG_FOLDERS) + list(CANID_FOLDERS) + [f"other_{i}" for i in range(875)]
    assert_ontology(folders)


def test_assert_ontology_rejects_wrong_count() -> None:
    try:
        assert_ontology(["chihuahua", "timber_wolf"])
    except Exception as exc:
        assert "Expected 1000" in str(exc)
    else:
        raise AssertionError("assert_ontology should have failed")
