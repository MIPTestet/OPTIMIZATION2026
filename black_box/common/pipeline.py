"""
File: black_box/common/pipeline.py — Shared data preparation helpers.

Extracted from the white-box main.py so both baseline and hybrid scripts can
reuse: correctness filtering, target-label generation and imagenette-subset
label remapping.
"""

import random
from typing import Tuple

import torch
import torch.nn as nn


@torch.no_grad()
def filter_correct_predictions(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    batch_size: int = 50,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep only correctly-classified images — attacking misclassified
    samples is meaningless. Returns (images, labels, kept_index)."""
    model.eval()
    correct_mask = []
    for i in range(0, len(images), batch_size):
        batch_imgs = images[i : i + batch_size].to(device)
        batch_labs = labels[i : i + batch_size].to(device)
        logits = model(batch_imgs)
        preds = torch.argmax(logits, dim=1)
        correct_mask.append(preds == batch_labs)
    correct_mask = torch.cat(correct_mask).cpu()
    kept = correct_mask.nonzero(as_tuple=True)[0]
    return images[kept], labels[kept], kept


@torch.no_grad()
def filter_correct_by_both(
    model_a: nn.Module,
    model_b: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
    batch_size: int = 50,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Keep images that BOTH models classify correctly. Needed for Hybrid so
    we can trust both the surrogate (WB) and the target (BB) baselines."""
    keep = []
    for i in range(0, len(images), batch_size):
        batch_imgs = images[i : i + batch_size].to(device)
        batch_labs = labels[i : i + batch_size].to(device)
        pred_a = torch.argmax(model_a(batch_imgs), dim=1)
        pred_b = torch.argmax(model_b(batch_imgs), dim=1)
        keep.append((pred_a == batch_labs) & (pred_b == batch_labs))
    keep = torch.cat(keep).cpu()
    idx = keep.nonzero(as_tuple=True)[0]
    return images[idx], labels[idx]


def generate_target_labels(
    labels: torch.Tensor,
    num_classes: int,
    targeted: bool = True,
    seed: int = 42,
) -> torch.Tensor:
    """
    Targeted mode: sample a class != true label per example (reproducible).
    Untargeted mode: target = true label (attack pushes loss upward).
    """
    if not targeted:
        return labels.clone()

    rng = random.Random(seed)
    targets = []
    for i in range(len(labels)):
        t = int(labels[i].item())
        c = rng.randrange(num_classes)
        while c == t:
            c = rng.randrange(num_classes)
        targets.append(c)
    return torch.tensor(targets, dtype=torch.long)


@torch.no_grad()
def remap_subset_labels(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    dataset,
    device: torch.device,
) -> torch.Tensor:
    """
    ImageFolder assigns 0..K-1 labels by folder order. If the dataset is a
    sub-sample of ImageNet (e.g. Imagenette with 10 classes), those indices
    do not match torchvision's 1000-class head. We recover the model's index
    per subset-class by running a single sample per class through the model
    and trusting its top-1 prediction (assumes most samples are correctly
    classified, which is the case for pretrained ImageNet networks).
    """
    class_to_idx = dataset.class_to_idx
    num_classes_subset = len(class_to_idx)
    if num_classes_subset >= 1000:
        return labels

    remap = {}
    for folder_label in range(num_classes_subset):
        idx = (labels == folder_label).nonzero(as_tuple=True)[0]
        if len(idx) == 0:
            continue
        sample = images[idx[0]].unsqueeze(0).to(device)
        remap[folder_label] = int(torch.argmax(model(sample), dim=1).item())

    if len(set(remap.values())) != len(remap):
        raise RuntimeError(
            f"Label remap produced duplicates: {remap}. "
            "The dataset may contain mostly misclassified samples — "
            "please provide real ImageNet validation labels instead."
        )
    return torch.tensor([remap[int(l.item())] for l in labels], dtype=torch.long)
