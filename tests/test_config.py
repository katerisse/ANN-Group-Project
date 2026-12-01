from pathlib import Path

import pytest

from clip_unlearning.config import BaseConfig, DataConfig, load_toml
from clip_unlearning.errors import ConfigError

DATA_TOML = """
[data]
root = "/tmp/not-real"
manifest_path = "data/manifests/test.csv"
embeddings_path = "artifacts/embeddings/test.npz"
image_extensions = [".jpg", ".jpeg"]
class_index = "sorted_folder_names"
ontology_source = "issue_5"
expected_classes = 1000
train_per_class = 100
relearn_per_dog_class = 20
tune_per_class = 25
test_per_class = 25

[audit]
hash_algorithm = "sha256"
phash_hash_size = 8
phash_highfreq_factor = 4
phash_max_hamming = 4
"""

BASE_TOML = """
[project]
seed = 7
num_seeds = 2
device = "cpu"
model_name = "ViT-B-16"
pretrained = "laion2b_s34b_b88k"
pooled_dim = 768
embedding_dim = 512

[train]
alpha = 1.0
lambda_retain = 0.5
lambda_anchor = 0.1
steps = 3
batch_size = 8
lr = 1e-4
log_every = 1

[eval]
bootstrap_samples = 10
ci = 0.95
knn_k = 3
retrieval_ks = [1, 5]
tpr_at_fpr = 0.01
"""


def test_data_config_from_toml(tmp_path: Path) -> None:
    path = tmp_path / "data.toml"
    path.write_text(DATA_TOML)
    config = DataConfig.from_toml(path)
    assert config.root == Path("/tmp/not-real")
    assert config.image_extensions == (".jpg", ".jpeg")
    assert config.phash_max_hamming == 4

    path.write_text(DATA_TOML.replace('"/tmp/not-real"', '"/tmp/override"'))
    config = DataConfig.from_toml(path)
    assert config.root == Path("/tmp/override")


def test_data_config_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "data.toml"
    path.write_text(DATA_TOML)
    monkeypatch.setenv("CLIP_UNLEARN_DATA_ROOT", "/tmp/from-env")
    assert DataConfig.from_toml(path).root == Path("/tmp/from-env")


def test_base_config_from_toml(tmp_path: Path) -> None:
    path = tmp_path / "base.toml"
    path.write_text(BASE_TOML)
    config = BaseConfig.from_toml(path)
    assert config.seed == 7
    assert config.train.steps == 3
    assert config.eval.retrieval_ks == (1, 5)
    assert config.pretrained == "laion2b_s34b_b88k"


def test_load_toml_missing(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_toml(tmp_path / "missing.toml")


def test_repository_configs_are_parseable() -> None:
    root = Path(__file__).resolve().parents[1]
    data = DataConfig.from_toml(root / "configs/data.toml")
    base = BaseConfig.from_toml(root / "configs/base.toml")
    assert data.expected_classes == 1000
    assert base.num_seeds == 5
