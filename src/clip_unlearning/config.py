"""Typed configuration loading for the CLIP unlearning pipeline."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .errors import ConfigError


def load_toml(path: str | Path) -> dict[str, Any]:
    path = Path(path).expanduser()
    if not path.is_file():
        raise ConfigError(f"Missing config file: {path}")
    with path.open("rb") as handle:
        return tomllib.load(handle)


def expand_path(value: str | Path) -> Path:
    """Expand ~ and environment variables in a configured path."""
    return Path(os.path.expandvars(str(value))).expanduser()


@dataclass(frozen=True)
class DataConfig:
    root: Path
    manifest_path: Path
    embeddings_path: Path
    image_extensions: tuple[str, ...]
    class_index: str
    ontology_source: str
    expected_classes: int
    train_per_class: int
    relearn_per_dog_class: int
    tune_per_class: int
    test_per_class: int
    hash_algorithm: str
    phash_hash_size: int
    phash_highfreq_factor: int
    phash_max_hamming: int

    @classmethod
    def from_toml(cls, path: str | Path) -> "DataConfig":
        raw = load_toml(path)
        data = raw.get("data")
        audit = raw.get("audit", {})
        if not isinstance(data, dict):
            raise ConfigError(f"Config {path} has no [data] table")

        root_value = os.environ.get("CLIP_UNLEARN_DATA_ROOT", data.get("root"))
        if not root_value:
            raise ConfigError("data.root is required or set CLIP_UNLEARN_DATA_ROOT")

        def required(key: str) -> Any:
            if key not in data:
                raise ConfigError(f"data.{key} is required in {path}")
            return data[key]

        extensions = tuple(str(x).lower() for x in required("image_extensions"))
        if not extensions:
            raise ConfigError("data.image_extensions must not be empty")

        return cls(
            root=expand_path(root_value),
            manifest_path=expand_path(required("manifest_path")),
            embeddings_path=expand_path(required("embeddings_path")),
            image_extensions=extensions,
            class_index=str(required("class_index")),
            ontology_source=str(required("ontology_source")),
            expected_classes=int(required("expected_classes")),
            train_per_class=int(required("train_per_class")),
            relearn_per_dog_class=int(required("relearn_per_dog_class")),
            tune_per_class=int(required("tune_per_class")),
            test_per_class=int(required("test_per_class")),
            hash_algorithm=str(audit.get("hash_algorithm", "sha256")),
            phash_hash_size=int(audit.get("phash_hash_size", 8)),
            phash_highfreq_factor=int(audit.get("phash_highfreq_factor", 4)),
            phash_max_hamming=int(audit.get("phash_max_hamming", 4)),
        )


@dataclass(frozen=True)
class TrainConfig:
    method: str
    alpha: float
    lambda_retain: float
    lambda_anchor: float
    steps: int
    batch_size: int
    lr: float
    log_every: int


@dataclass(frozen=True)
class EvalConfig:
    bootstrap_samples: int
    ci: float
    knn_k: int
    retrieval_ks: tuple[int, ...]
    tpr_at_fpr: float


@dataclass(frozen=True)
class BaseConfig:
    seed: int
    num_seeds: int
    device: str
    model_name: str
    pretrained: str | None
    pooled_dim: int
    embedding_dim: int
    train: TrainConfig
    eval: EvalConfig

    @classmethod
    def from_toml(cls, path: str | Path) -> "BaseConfig":
        raw = load_toml(path)
        project = raw.get("project")
        train = raw.get("train")
        evaluation = raw.get("eval")
        if not isinstance(project, dict):
            raise ConfigError(f"Config {path} has no [project] table")
        if not isinstance(train, dict):
            raise ConfigError(f"Config {path} has no [train] table")
        if not isinstance(evaluation, dict):
            raise ConfigError(f"Config {path} has no [eval] table")

        pretrained = project.get("pretrained")
        return cls(
            seed=int(project.get("seed", 42)),
            num_seeds=int(project.get("num_seeds", 5)),
            device=str(project.get("device", "auto")),
            model_name=str(project["model_name"]),
            pretrained=None if pretrained in (None, "", "none") else str(pretrained),
            pooled_dim=int(project.get("pooled_dim", 768)),
            embedding_dim=int(project.get("embedding_dim", 512)),
            train=TrainConfig(
                method=str(train.get("method", "neggrad_plus")),
                alpha=float(train.get("alpha", 1.0)),
                lambda_retain=float(train.get("lambda_retain", 1.0)),
                lambda_anchor=float(train.get("lambda_anchor", 0.0)),
                steps=int(train.get("steps", 200)),
                batch_size=int(train.get("batch_size", 64)),
                lr=float(train.get("lr", 1e-4)),
                log_every=int(train.get("log_every", 25)),
            ),
            eval=EvalConfig(
                bootstrap_samples=int(evaluation.get("bootstrap_samples", 1000)),
                ci=float(evaluation.get("ci", 0.95)),
                knn_k=int(evaluation.get("knn_k", 10)),
                retrieval_ks=tuple(int(k) for k in evaluation.get("retrieval_ks", [1, 5])),
                tpr_at_fpr=float(evaluation.get("tpr_at_fpr", 0.01)),
            ),
        )
