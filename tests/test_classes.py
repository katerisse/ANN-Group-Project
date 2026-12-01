from unlearning.classes import CANID_1B, DOG_1B, Group, load_class_index


def test_index_has_expected_classes_and_groups():
    index = load_class_index()

    assert index.get(0).imagenet_index_1b == 1
    assert index.get(999).imagenet_index_1b == 1000
    assert len(index.indices(Group.DOG)) == 118
    assert len(index.indices(Group.CANID)) == 7
    assert len(index.indices(Group.OTHER)) == 875
    assert index.indices(Group.DOG) == tuple(range(151, 269))
    assert index.indices(Group.CANID) == tuple(range(269, 276))
    assert len(index.indices(Group.CANID) + index.indices(Group.OTHER)) == 882


def test_group_boundaries_use_class_names():
    index = load_class_index()
    by_name = {
        info.name: info.model_index_0b for info in index._by_index.values()
    }

    assert index.group(by_name["sea_lion"]) == Group.OTHER  # 1-based 151
    assert index.group(by_name["Chihuahua"]) == Group.DOG  # 1-based 152
    assert index.group(by_name["Mexican_hairless"]) == Group.DOG  # 1-based 269
    assert index.group(by_name["timber_wolf"]) == Group.CANID  # 1-based 270
    assert index.group(by_name["African_hunting_dog"]) == Group.CANID  # 1-based 276
    assert index.group(by_name["hyena"]) == Group.OTHER  # 1-based 277


def test_synset_mapping_check():
    from unlearning.classes import check_synset_mapping

    index = load_class_index()
    synsets = {info.synset for info in index._by_index.values()}

    assert check_synset_mapping(index, synsets) == []
    assert check_synset_mapping(index, synsets - {"n01440764"}) == ["n01440764"]


def test_range_constants():
    assert len(DOG_1B) == 118
    assert len(CANID_1B) == 7
    assert min(DOG_1B) == 152
    assert max(DOG_1B) == 269
    assert min(CANID_1B) == 270
    assert max(CANID_1B) == 276
