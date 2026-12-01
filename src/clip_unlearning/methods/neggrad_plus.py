"""NegGrad+ on cached pooled CLIP features with a projection-only parameter."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression


@dataclass(frozen=True)
class NegGradPlusConfig:
    alpha: float = 1.0
    lambda_retain: float = 1.0
    lambda_anchor: float = 0.1
    steps: int = 200
    batch_size: int = 64
    lr: float = 1e-4
    log_every: int = 25


@dataclass
class NegGradPlusResult:
    projection: torch.Tensor
    history: list[dict[str, float]]


def pc_grad(grads: list[torch.Tensor]) -> list[torch.Tensor]:
    """Project conflicting gradients so they do not directly oppose each other."""
    adjusted = [gradient.clone() for gradient in grads]
    for i in range(len(adjusted)):
        for j in range(len(adjusted)):
            if i == j:
                continue
            dot = float((adjusted[i] * adjusted[j]).sum())
            norm_sq = float((adjusted[j] * adjusted[j]).sum())
            if dot < 0 and norm_sq > 1e-12:
                adjusted[i] = adjusted[i] - (dot / norm_sq) * adjusted[j]
    return adjusted


def _probe_tensors(
    dog_probe: LogisticRegression,
    retain_probe: LogisticRegression,
    *,
    num_retain_classes: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dog_coef = np.asarray(dog_probe.coef_, dtype=np.float32)
    if dog_coef.ndim == 2 and dog_coef.shape[0] == 1:
        dog_coef = dog_coef[0]
    dog_w = torch.as_tensor(dog_coef, device=device, dtype=dtype)
    dog_b = torch.as_tensor(np.asarray(dog_probe.intercept_, dtype=np.float32), device=device, dtype=dtype)

    retain_coef = np.asarray(retain_probe.coef_, dtype=np.float32)
    retain_intercept = np.asarray(retain_probe.intercept_, dtype=np.float32).reshape(-1)
    if retain_coef.ndim == 2 and retain_coef.shape[0] == 1 and num_retain_classes == 2:
        # sklearn stores binary logistic regression as one row; expand to two-class logits.
        retain_coef = np.vstack([-retain_coef[0], retain_coef[0]])
        retain_intercept = np.array([-retain_intercept[0], retain_intercept[0]], dtype=np.float32)
    retain_w = torch.as_tensor(retain_coef, device=device, dtype=dtype)
    retain_b = torch.as_tensor(retain_intercept, device=device, dtype=dtype)
    return dog_w, dog_b, retain_w, retain_b


def train_neggrad_plus(
    *,
    pooled: np.ndarray,
    dog_indices: np.ndarray,
    retain_indices: np.ndarray,
    retain_labels: np.ndarray,
    dog_probe: LogisticRegression,
    retain_probe: LogisticRegression,
    initial_projection: torch.Tensor,
    config: NegGradPlusConfig,
    seed: int = 0,
    device: str | torch.device = "cpu",
) -> NegGradPlusResult:
    """Ascent on the frozen dog probe, descent on the frozen retain probe.

    Only the 768x512 visual projection is updated. Pooled 768-d features are cached,
    so the vision encoder and text tower never receive gradients.
    """
    if len(dog_indices) == 0 or len(retain_indices) == 0:
        raise ValueError("NegGrad+ requires non-empty dog and retain training indices")

    resolved = torch.device(device)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    projection = torch.as_tensor(
        np.asarray(initial_projection.detach().cpu(), dtype=np.float32),
        device=resolved,
        dtype=torch.float32,
    ).clone().requires_grad_(True)
    anchor = projection.detach().clone()
    features = torch.as_tensor(np.asarray(pooled, dtype=np.float32), device=resolved)

    dog_w, dog_b, retain_w, retain_b = _probe_tensors(
        dog_probe,
        retain_probe,
        num_retain_classes=len(retain_probe.classes_),
        device=resolved,
        dtype=torch.float32,
    )
    label_to_row = {int(label): row for row, label in enumerate(retain_probe.classes_)}

    try:
        retain_rows = np.asarray([label_to_row[int(label)] for label in retain_labels], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"Retain label {exc} was not seen by the frozen retain probe") from exc

    dog_pool = torch.as_tensor(np.asarray(dog_indices, dtype=np.int64), device=resolved)
    retain_pool = torch.as_tensor(np.asarray(retain_indices, dtype=np.int64), device=resolved)
    retain_target = torch.as_tensor(retain_rows, device=resolved, dtype=torch.long)

    history: list[dict[str, float]] = []
    for step in range(config.steps):
        dog_positions = torch.randint(len(dog_pool), (config.batch_size,), generator=generator)
        retain_positions = torch.randint(len(retain_pool), (config.batch_size,), generator=generator)
        dog_batch = dog_pool[dog_positions]
        retain_batch = retain_pool[retain_positions]

        dog_embedding = F.normalize(features[dog_batch] @ projection, dim=-1)
        retain_embedding = F.normalize(features[retain_batch] @ projection, dim=-1)

        dog_logits = dog_embedding @ dog_w + dog_b
        loss_dog = F.binary_cross_entropy_with_logits(dog_logits, torch.ones_like(dog_logits))

        retain_logits = retain_embedding @ retain_w.T + retain_b
        loss_retain = F.cross_entropy(retain_logits, retain_target[retain_positions])

        loss_anchor = ((projection - anchor) ** 2).sum()

        grad_dog = torch.autograd.grad(loss_dog, projection, retain_graph=True)[0]
        grad_retain = torch.autograd.grad(loss_retain, projection, retain_graph=True)[0]
        grad_anchor = torch.autograd.grad(loss_anchor, projection)[0]

        # Gradient ascent on dog loss == descent on -loss_dog.
        forget_direction = -grad_dog
        forget_direction, retain_direction = pc_grad([forget_direction, grad_retain])
        combined = (
            config.alpha * forget_direction
            + config.lambda_retain * retain_direction
            + config.lambda_anchor * grad_anchor
        )

        with torch.no_grad():
            projection -= config.lr * combined

        if config.log_every and (step % config.log_every == 0 or step == config.steps - 1):
            history.append(
                {
                    "step": float(step),
                    "loss_dog": float(loss_dog.detach()),
                    "loss_retain": float(loss_retain.detach()),
                    "loss_anchor": float(loss_anchor.detach()),
                    "grad_norm": float(combined.norm()),
                }
            )

    return NegGradPlusResult(projection=projection.detach().clone(), history=history)
