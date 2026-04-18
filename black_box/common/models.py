"""
File: black_box/common/models.py — Model wrappers & factory.

Provides:
  - NormalizedModel: wraps a torchvision classifier so it accepts inputs in [0,1]
    and applies ImageNet normalization internally. This lets the attacks operate
    in raw pixel space (clip_min=0, clip_max=1 — matches the paper).
  - build_model(name, device): returns (wrapped_model, native_image_size).
"""

import torch
import torch.nn as nn
import torchvision.models as tvm


class NormalizedModel(nn.Module):
    """Accept inputs in [0, 1], normalize internally with ImageNet stats."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        return self.model(x)


def build_model(name: str, device: torch.device):
    """
    Returns (NormalizedModel on device, native image size).

    Supported names: 'resnet50', 'inception_v3'.
    """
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
        raise ValueError(f"Unknown model name: {name}")

    base.eval()
    wrapped = NormalizedModel(base).to(device).eval()
    for p in wrapped.parameters():
        p.requires_grad_(False)
    return wrapped, image_size
