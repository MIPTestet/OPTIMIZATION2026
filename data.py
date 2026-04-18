"""
data.py — ImageNet Subset Data Loader

Loads a small subset of ImageNet validation images using torchvision.datasets.ImageFolder.
Images are returned in [0, 1] range (no ImageNet normalization — that is done
inside the model wrapper so the attack operates in pixel space [0, 1],
matching the original paper's convention: clip_min=0, clip_max=1).
"""

import os
import random
import torch
import numpy as np
from torch.utils.data import Subset
from torchvision import datasets, transforms


def load_imagenet_subset(data_dir, num_samples=100, image_size=224, seed=42):
    """
    Load a random subset of ImageNet validation images.

    The data_dir should point to a directory in ImageFolder format:
        data_dir/
            class_0/
                img_0.JPEG
                img_1.JPEG
                ...
            class_1/
                ...

    For ImageNet validation, this is typically the 'val/' folder after
    reorganization with the standard script.

    For quick testing, you can use Imagenette (10-class ImageNet subset):
        wget https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz
        tar -xzf imagenette2-320.tgz
        Then use data_dir='imagenette2-320/val'

    Args:
        data_dir:    Path to ImageFolder-format directory
        num_samples: Number of images to use (default: 100)
        image_size:  Resize/crop size (default: 224 for ResNet)
        seed:        Random seed for reproducible subset selection

    Returns:
        images:  [N, 3, H, W] tensor in [0, 1]
        labels:  [N] integer tensor of class indices
        dataset: the underlying torchvision dataset (for label mapping etc.)
    """
    # Transform: resize + center crop + convert to tensor [0, 1]
    # No ImageNet normalization here — that happens inside the model wrapper
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),  # Converts PIL [0, 255] to tensor [0.0, 1.0]
    ])

    dataset = datasets.ImageFolder(data_dir, transform=transform)

    # Select a reproducible random subset
    random.seed(seed)
    total = len(dataset)
    num_samples = min(num_samples, total)
    indices = random.sample(range(total), num_samples)
    subset = Subset(dataset, indices)

    # Load all images into memory
    images = []
    labels = []
    for img, label in subset:
        images.append(img)
        labels.append(label)

    images = torch.stack(images)  # [N, 3, H, W]
    labels = torch.tensor(labels, dtype=torch.long)  # [N]

    print(f"Loaded {len(images)} images from {data_dir}")
    print(f"Image shape: {images.shape}, Labels shape: {labels.shape}")
    print(f"Pixel range: [{images.min():.3f}, {images.max():.3f}]")
    print(f"Number of unique classes: {len(torch.unique(labels))}")

    return images, labels, dataset
