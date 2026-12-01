"""OpenCLIP loading and projection-only feature access."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import open_clip
import torch
import torch.nn as nn
import torch.nn.functional as F

from .hashing import sha256_file
from .errors import ClipUnlearningError


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve the requested device, preferring MPS on Apple Silicon."""
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def module_state_checksum(module: nn.Module) -> str:
    """Stable SHA-256 over a module's named parameters."""
    digest = hashlib.sha256()
    for name, parameter in sorted(module.named_parameters()):
        digest.update(name.encode("utf-8"))
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def text_tower_checksum(model: nn.Module) -> str:
    """Checksum of every parameter except the visual tower.

    OpenCLIP 4.2.2 keeps text parameters on the top-level CLIP module rather than
    exposing a ``model.text`` child, so the visual subtree is excluded by name.
    """
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        if name.startswith("visual."):
            continue
        digest.update(name.encode("utf-8"))
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def checkpoint_sha256(model_name: str, pretrained: str, cache_dir: str | Path | None = None) -> str:
    """Download/resolve the OpenCLIP checkpoint and hash the file on disk."""
    cfg = open_clip.get_pretrained_cfg(model_name, pretrained)
    path = open_clip.pretrained.download_pretrained(cfg, cache_dir=str(cache_dir) if cache_dir else None)
    return sha256_file(path)


def freeze_encoders(model: nn.Module) -> nn.Parameter:
    """Freeze everything, then make only ``visual.proj`` trainable."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    visual = getattr(model, "visual", None)
    projection = getattr(visual, "proj", None) if visual is not None else None
    if not isinstance(projection, nn.Parameter):
        raise ClipUnlearningError(
            "This OpenCLIP version has no trainable visual.proj parameter; "
            f"found {type(visual).__name__ if visual is not None else None}. "
            "The issue #4 plan assumes OpenCLIP 4.2.2's visual.proj."
        )
    projection.requires_grad_(True)
    return projection


@dataclass
class ModelBundle:
    model: nn.Module
    preprocess: Any
    tokenizer: Any
    device: torch.device
    metadata: dict[str, Any]

    @property
    def projection(self) -> nn.Parameter:
        projection = getattr(self.model.visual, "proj", None)
        if not isinstance(projection, nn.Parameter):
            raise ClipUnlearningError("visual.proj is missing")
        return projection

    def projection_tensor(self) -> torch.Tensor:
        return self.projection.detach().clone()

    def set_projection(self, value: torch.Tensor) -> None:
        with torch.no_grad():
            self.projection.copy_(value.to(device=self.projection.device, dtype=self.projection.dtype))

    def trainable_parameter_names(self) -> list[str]:
        return [name for name, parameter in self.model.named_parameters() if parameter.requires_grad]

    def pooled_features(self, images: torch.Tensor) -> torch.Tensor:
        """Return 768-d pooled vision features before the projection matrix."""
        visual = self.model.visual
        if hasattr(visual, "trunk"):
            raise ClipUnlearningError(
                "Pooled-feature hook needs adaptation for this OpenCLIP visual type "
                f"({type(visual).__name__}); verified against 4.2.2 VisionTransformer."
            )
        with torch.no_grad(), torch.inference_mode():
            self.model.eval()
            tokens = visual._embeds(images.to(self.device))
            tokens = visual.transformer(tokens)
            pooled, _ = visual._pool(tokens)
        return pooled

    def projected_embeddings(
        self,
        images: torch.Tensor,
        *,
        projection: torch.Tensor | None = None,
        normalize: bool = True,
    ) -> torch.Tensor:
        pooled = self.pooled_features(images)
        matrix = self.projection if projection is None else projection.to(pooled.device)
        with torch.no_grad(), torch.inference_mode():
            embedded = pooled @ matrix.to(dtype=pooled.dtype)
            if normalize:
                embedded = F.normalize(embedded, dim=-1)
        return embedded

    def text_embeddings(self, prompts: Sequence[str], *, normalize: bool = True) -> torch.Tensor:
        tokens = self.tokenizer(list(prompts)).to(self.device)
        with torch.no_grad(), torch.inference_mode():
            embedded = self.model.encode_text(tokens)
            if normalize:
                embedded = F.normalize(embedded, dim=-1)
        return embedded


def load_model(
    *,
    model_name: str,
    pretrained: str | None,
    device: str | torch.device = "auto",
    record_checksum: bool = False,
    cache_dir: str | Path | None = None,
    init_seed: int | None = None,
) -> ModelBundle:
    """Load OpenCLIP, freeze encoders, and expose only the visual projection."""
    resolved = device if isinstance(device, torch.device) else resolve_device(device)
    if pretrained is None and init_seed is not None:
        torch.manual_seed(init_seed)
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained=pretrained,
        device=str(resolved),
        cache_dir=str(cache_dir) if cache_dir else None,
    )
    projection = freeze_encoders(model)
    tokenizer = open_clip.get_tokenizer(model_name)
    metadata: dict[str, Any] = {
        "model_name": model_name,
        "pretrained": pretrained,
        "init_seed": init_seed,
        "device": str(resolved),
        "open_clip_version": open_clip.__version__,
        "torch_version": torch.__version__,
        "pooled_dim": int(projection.shape[0]),
        "embedding_dim": int(projection.shape[1]),
        "trainable_parameters": ["visual.proj"],
        "checkpoint_sha256": None,
        "synset_validation": "TODO: validate sorted folder names against official synset mapping",
    }
    if record_checksum:
        if not pretrained:
            raise ClipUnlearningError("record_checksum requires a pretrained checkpoint tag")
        metadata["checkpoint_sha256"] = checkpoint_sha256(model_name, pretrained, cache_dir)
    return ModelBundle(model=model, preprocess=preprocess, tokenizer=tokenizer, device=resolved, metadata=metadata)
