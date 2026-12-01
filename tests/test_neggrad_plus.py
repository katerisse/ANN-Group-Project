import numpy as np
import torch

from clip_unlearning.methods import NegGradPlusConfig, train_neggrad_plus
from clip_unlearning.methods.neggrad_plus import pc_grad
from clip_unlearning.probes import fit_binary_probe, fit_retain_probe


def _synthetic_arrays(seed: int = 0):
    rng = np.random.default_rng(seed)
    projection = torch.as_tensor(rng.normal(size=(768, 512)), dtype=torch.float32)
    n_per_class = 20
    dog = rng.normal(loc=0.3, scale=0.1, size=(n_per_class, 768))
    retain_a = rng.normal(loc=-0.3, scale=0.1, size=(n_per_class, 768))
    retain_b = rng.normal(loc=0.0, scale=0.1, size=(n_per_class, 768)) + np.eye(768)[0] * 0.5
    retain = np.vstack([retain_a, retain_b])
    pooled = np.vstack([dog, retain])
    dog_labels = np.array([1] * n_per_class + [0] * (2 * n_per_class))
    retain_labels = np.array([100] * n_per_class + [200] * n_per_class)
    embeddings = pooled @ projection.numpy()
    return pooled, projection, embeddings, dog_labels, retain_labels


def test_pc_grad_removes_conflict() -> None:
    a = torch.tensor([1.0, 0.0])
    b = torch.tensor([-1.0, 0.0])
    adjusted_a, adjusted_b = pc_grad([a, b])
    assert float(torch.dot(adjusted_a, adjusted_b)) >= -1e-6


def test_neggrad_plus_updates_only_projection() -> None:
    pooled, projection, embeddings, dog_labels, retain_labels = _synthetic_arrays()
    dog_probe = fit_binary_probe(embeddings, dog_labels, seed=0)
    retain_probe = fit_retain_probe(embeddings[len(dog_labels) - 40 :], retain_labels, seed=0)

    dog_indices = np.arange(20)
    retain_indices = np.arange(20, 60)
    result = train_neggrad_plus(
        pooled=pooled,
        dog_indices=dog_indices,
        retain_indices=retain_indices,
        retain_labels=retain_labels,
        dog_probe=dog_probe,
        retain_probe=retain_probe,
        initial_projection=projection,
        config=NegGradPlusConfig(alpha=1.0, lambda_retain=1.0, lambda_anchor=0.1, steps=3, batch_size=8, lr=1e-3, log_every=1),
        seed=0,
        device="cpu",
    )
    assert tuple(result.projection.shape) == (768, 512)
    assert not torch.allclose(result.projection, projection, atol=1e-8)
    assert len(result.history) == 3
