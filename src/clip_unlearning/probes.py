"""Frozen and freshly refit linear probes on CLIP embeddings."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression


@dataclass
class ProbeBundle:
    dog: LogisticRegression          # dog vs non-dog, binary
    retain: LogisticRegression       # fine-grained retain classes

    def as_dict(self) -> dict[str, LogisticRegression]:
        return {"dog": self.dog, "retain": self.retain}


def fit_binary_probe(
    embeddings: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
    C: float = 1.0,
    max_iter: int = 1000,
) -> LogisticRegression:
    """Fit a class-balanced logistic-regression dog probe."""
    y = np.asarray(labels).astype(int)
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Binary probe labels must be exactly 0 and 1")
    return LogisticRegression(
        C=C,
        class_weight="balanced",
        max_iter=max_iter,
        random_state=seed,
        solver="lbfgs",
    ).fit(np.asarray(embeddings), y)


def fit_retain_probe(
    embeddings: np.ndarray,
    labels: np.ndarray,
    *,
    seed: int,
    C: float = 1.0,
    max_iter: int = 500,
) -> LogisticRegression:
    """Fit a fine-grained probe over retained ImageNet classes."""
    return LogisticRegression(
        C=C,
        max_iter=max_iter,
        random_state=seed,
        solver="lbfgs",
    ).fit(np.asarray(embeddings), np.asarray(labels).astype(int))


def fit_probe_bundle(
    embeddings: np.ndarray,
    *,
    dog_labels: np.ndarray,
    retain_embeddings: np.ndarray,
    retain_labels: np.ndarray,
    seed: int,
) -> ProbeBundle:
    return ProbeBundle(
        dog=fit_binary_probe(embeddings, dog_labels, seed=seed),
        retain=fit_retain_probe(retain_embeddings, retain_labels, seed=seed),
    )


def binary_scores(probe: LogisticRegression, embeddings: np.ndarray) -> np.ndarray:
    """Return one continuous score per row (positive class = dog)."""
    scores = probe.decision_function(np.asarray(embeddings))
    return np.asarray(scores).reshape(-1)


def save_probes(probes: ProbeBundle, path: str | Path) -> None:
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(probes.as_dict(), path)


def load_probes(path: str | Path) -> ProbeBundle:
    payload = joblib.load(Path(path).expanduser())
    if not isinstance(payload, dict) or set(payload) != {"dog", "retain"}:
        raise ValueError(f"Unexpected probe bundle format in {path}")
    return ProbeBundle(dog=payload["dog"], retain=payload["retain"])
