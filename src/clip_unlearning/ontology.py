"""Versioned dog/canid ontology for the ImageNet class-folder download.

The local class index is derived from sorted folder names, as requested in issue #4.
Group membership comes from issue #5's 118 dog / 7 canid / 875 other ontology.

TODO: validate sorted folder names against LOC_synset_mapping.txt / devkit meta.mat.
The numeric ranges written in issue #5 (1-based 151-268 dogs, 269-275 canids) are
off by one relative to this local class-folder ordering. The class *names* are
unambiguous, so this file encodes the intended sets explicitly:
- dogs: Chihuahua through Mexican hairless (118 classes)
- canids: timber wolf through African hunting dog (7 classes)
"""

from __future__ import annotations

from .errors import DataError

ISSUE5_COUNTS = {
    "dog": 118,
    "canid": 7,
    "other": 875,
    "retain": 882,  # canid + other
}

SYNSET_VALIDATION_TODO = (
    "TODO: validate sorted folder names against LOC_synset_mapping.txt / devkit meta.mat"
)

DOG_FOLDERS: tuple[str, ...] = (
    "affenpinscher",
    "afghan_hound",
    "airedale",
    "american_staffordshire_terrier",
    "appenzeller",
    "australian_terrier",
    "basenji",
    "basset",
    "beagle",
    "bedlington_terrier",
    "bernese_mountain_dog",
    "black_and_tan_coonhound",
    "blenheim_spaniel",
    "bloodhound",
    "bluetick",
    "border_collie",
    "border_terrier",
    "borzoi",
    "boston_bull",
    "bouvier_des_flandres",
    "boxer",
    "brabancon_griffon",
    "briard",
    "brittany_spaniel",
    "bull_mastiff",
    "cairn",
    "cardigan_welsh_corgi",
    "chesapeake_bay_retriever",
    "chihuahua",
    "chow",
    "clumber",
    "cocker_spaniel",
    "collie",
    "curly_coated_retriever",
    "dalmatian",
    "dandie_dinmont",
    "doberman",
    "english_foxhound",
    "english_setter",
    "english_springer",
    "entlebucher",
    "eskimo_dog",
    "flat_coated_retriever",
    "french_bulldog",
    "german_shepherd",
    "german_short_haired_pointer",
    "giant_schnauzer",
    "golden_retriever",
    "gordon_setter",
    "great_dane",
    "great_pyrenees",
    "greater_swiss_mountain_dog",
    "groenendael",
    "ibizan_hound",
    "irish_setter",
    "irish_terrier",
    "irish_water_spaniel",
    "irish_wolfhound",
    "italian_greyhound",
    "japanese_spaniel",
    "keeshond",
    "kelpie",
    "kerry_blue_terrier",
    "komondor",
    "kuvasz",
    "labrador_retriever",
    "lakeland_terrier",
    "leonberg",
    "lhasa",
    "malamute",
    "malinois",
    "maltese_dog",
    "mexican_hairless",
    "miniature_pinscher",
    "miniature_poodle",
    "miniature_schnauzer",
    "newfoundland",
    "norfolk_terrier",
    "norwegian_elkhound",
    "norwich_terrier",
    "old_english_sheepdog",
    "otterhound",
    "papillon",
    "pekinese",
    "pembroke",
    "pomeranian",
    "pug",
    "redbone",
    "rhodesian_ridgeback",
    "rottweiler",
    "saint_bernard",
    "saluki",
    "samoyed",
    "schipperke",
    "scotch_terrier",
    "scottish_deerhound",
    "sealyham_terrier",
    "shetland_sheepdog",
    "shih_tzu",
    "siberian_husky",
    "silky_terrier",
    "soft_coated_wheaten_terrier",
    "staffordshire_bullterrier",
    "standard_poodle",
    "standard_schnauzer",
    "sussex_spaniel",
    "tibetan_mastiff",
    "tibetan_terrier",
    "toy_poodle",
    "toy_terrier",
    "vizsla",
    "walker_hound",
    "weimaraner",
    "welsh_springer_spaniel",
    "west_highland_white_terrier",
    "whippet",
    "wire_haired_fox_terrier",
    "yorkshire_terrier",
)

CANID_FOLDERS: tuple[str, ...] = (
    "african_hunting_dog",
    "coyote",
    "dhole",
    "dingo",
    "red_wolf",
    "timber_wolf",
    "white_wolf",
)

_DOG_SET = frozenset(DOG_FOLDERS)
_CANID_SET = frozenset(CANID_FOLDERS)


def group_for_folder(folder: str) -> str:
    """Return ``dog``, ``canid``, or ``other`` for a local ImageNet folder name."""
    if folder in _DOG_SET:
        return "dog"
    if folder in _CANID_SET:
        return "canid"
    return "other"


def is_retain_folder(folder: str) -> bool:
    """Retain means every non-dog class, including canids."""
    return folder not in _DOG_SET


def assert_ontology(folders: list[str] | tuple[str, ...]) -> None:
    """Fail closed if the discovered folders do not match issue #5's ontology."""
    if len(folders) != 1000:
        raise DataError(f"Expected 1000 ImageNet class folders, found {len(folders)}")
    if len(set(folders)) != len(folders):
        raise DataError("Duplicate ImageNet class folder names found")

    counts = {"dog": 0, "canid": 0, "other": 0}
    for folder in folders:
        counts[group_for_folder(folder)] += 1

    expected = {
        "dog": ISSUE5_COUNTS["dog"],
        "canid": ISSUE5_COUNTS["canid"],
        "other": ISSUE5_COUNTS["other"],
    }
    if counts != expected:
        raise DataError(f"Ontology mismatch: expected {expected}, found {counts}")
