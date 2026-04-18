"""
File: black_box/common/models.py — Model wrappers & backend dispatch.

Every loaded model ends up as an nn.Module that:
  * accepts x in [0, 1] shaped [B, 3, H, W] (no external normalization needed)
  * returns raw logits tensor [B, num_classes]

Two backends are supported through ModelCfg.backend:
  * 'torchvision'  -> ResNet50 / Inception v3 from torchvision
  * 'transformers' -> any AutoModelForImageClassification on the HF Hub

The wrapper applies the per-model mean/std normalization internally so the
attack code can keep operating in raw pixel space (clip_min=0, clip_max=1).
"""

from __future__ import annotations

import logging
from typing import Tuple

import torch
import torch.nn as nn
import torchvision.models as tvm

from .config import ModelCfg

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------- wrappers


class NormalizedModel(nn.Module):
    """Wrap an nn.Module to accept [0,1] inputs and normalize internally.

    If `return_attr` is set, calls `getattr(model(x), return_attr)` — used for
    HF models that return ModelOutput objects with a `.logits` field.
    """

    def __init__(
        self,
        model: nn.Module,
        mean,
        std,
        return_attr: str = "",
    ):
        super().__init__()
        self.model = model
        self.return_attr = return_attr
        self.register_buffer("mean", torch.as_tensor(mean).view(1, 3, 1, 1).float())
        self.register_buffer("std", torch.as_tensor(std).view(1, 3, 1, 1).float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        out = self.model(x)
        if self.return_attr:
            out = getattr(out, self.return_attr)
        return out


# ---------------------------------------------------------- torchvision path


_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]


def _build_torchvision(name: str, device: torch.device, image_size_override=None):
    name = name.lower()
    if name == "resnet50":
        base = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1)
        image_size = 224
    elif name in ("inception_v3", "inception", "inceptionv3"):
        base = tvm.inception_v3(
            weights=tvm.Inception_V3_Weights.IMAGENET1K_V1,
            aux_logits=True,
        )
        base.aux_logits = False
        image_size = 299
    else:
        raise ValueError(f"Unknown torchvision model: {name}")

    base.eval()
    if image_size_override:
        image_size = int(image_size_override)
    wrapped = NormalizedModel(base, _IMAGENET_MEAN, _IMAGENET_STD).to(device).eval()
    for p in wrapped.parameters():
        p.requires_grad_(False)
    return wrapped, image_size


# --------------------------------------------------------- transformers path


def _infer_image_size(proc) -> int:
    """Best-effort image-size extraction from a HF image processor."""
    size = getattr(proc, "size", None)
    if size is None:
        crop_size = getattr(proc, "crop_size", None)
        if isinstance(crop_size, dict):
            return int(crop_size.get("height") or crop_size.get("width"))
        raise ValueError(
            f"Cannot infer image size from processor {type(proc).__name__}; "
            "please set target_model.image_size in config."
        )
    if isinstance(size, dict):
        if "height" in size:
            return int(size["height"])
        if "shortest_edge" in size:
            return int(size["shortest_edge"])
        # Some processors use {"longest_edge": ...}
        for key in ("longest_edge",):
            if key in size:
                return int(size[key])
    if isinstance(size, int):
        return size
    raise ValueError(
        f"Unrecognized processor size spec: {size!r}; "
        "please set target_model.image_size in config."
    )


def _build_transformers(
    name: str,
    device: torch.device,
    image_size_override=None,
    trust_remote_code: bool = False,
):
    try:
        from transformers import (
            AutoImageProcessor,
            AutoModelForImageClassification,
        )
    except ImportError as e:
        raise ImportError(
            "transformers backend requested but `transformers` is not installed. "
            "Install it with: pip install transformers"
        ) from e

    logger.info("loading HF model %s (trust_remote_code=%s)", name, trust_remote_code)
    base = AutoModelForImageClassification.from_pretrained(
        name, trust_remote_code=trust_remote_code
    )
    base.eval()

    try:
        proc = AutoImageProcessor.from_pretrained(
            name, trust_remote_code=trust_remote_code
        )
        mean = getattr(proc, "image_mean", _IMAGENET_MEAN)
        std = getattr(proc, "image_std", _IMAGENET_STD)
        inferred_size = _infer_image_size(proc) if image_size_override is None else None
    except Exception as e:
        logger.warning(
            "AutoImageProcessor failed (%s); falling back to ImageNet mean/std. "
            "Provide target_model.image_size in config if default (224) is wrong.",
            e,
        )
        mean, std, inferred_size = _IMAGENET_MEAN, _IMAGENET_STD, None

    image_size = int(image_size_override) if image_size_override else int(inferred_size or 224)
    num_classes = getattr(base.config, "num_labels", None) or 1000
    if num_classes != 1000:
        logger.warning(
            "HF model %s has num_labels=%d (not 1000). Attack still works but the "
            "ImageNet label remapping will break; make sure --targeted/generate_target_labels "
            "are sensible.",
            name, num_classes,
        )

    wrapped = NormalizedModel(base, mean, std, return_attr="logits").to(device).eval()
    for p in wrapped.parameters():
        p.requires_grad_(False)
    return wrapped, image_size


# -------------------------------------------------------------- dispatcher


def build_model(model_cfg: ModelCfg, device: torch.device) -> Tuple[nn.Module, int]:
    """Build (NormalizedModel on device, native image size) from a ModelCfg."""
    backend = model_cfg.backend.lower()
    if backend == "torchvision":
        return _build_torchvision(model_cfg.name, device, model_cfg.image_size)
    if backend in ("transformers", "hf", "huggingface"):
        return _build_transformers(
            model_cfg.name, device, model_cfg.image_size, model_cfg.trust_remote_code,
        )
    raise ValueError(f"Unknown model backend: {model_cfg.backend!r}")


def num_classes_of(model: nn.Module) -> int:
    """Best-effort class count for a wrapped model."""
    inner = getattr(model, "model", model)
    cfg = getattr(inner, "config", None)
    if cfg is not None and getattr(cfg, "num_labels", None):
        return int(cfg.num_labels)
    # Torchvision fallback: 1000-way head for both ResNet50 and Inception.
    return 1000
