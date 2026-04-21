"""
main.py — Entrypoint for Frank-Wolfe White-Box Adversarial Attack

Loads a pre-trained ResNet50, runs the FW white-box attack on a subset
of ImageNet, and saves adversarial examples as .pt tensors.

The attack logic is a 1:1 port of the original test_attack.py workflow:
  1. Load data
  2. Filter out misclassified images (only attack correctly classified ones)
  3. Generate target labels (for targeted attack)
  4. Run FW attack batch-by-batch
  5. Compute and report L2/Linf distortion statistics
  6. Save results

Usage:
    python -m white_box.main --data_dir path/to/imagenet/val --num_samples 100
"""

import os
import argparse
import random
import time
import json

import torch
import torch.nn as nn
import numpy as np
import torchvision.models as models

from white_box.fw_attack import FW, get_dist
from data import load_imagenet_subset


# =============================================================================
# Model wrapper — applies ImageNet normalization internally
# =============================================================================

class NormalizedModel(nn.Module):
    """
    Wraps a torchvision model so it accepts inputs in [0, 1] and
    applies ImageNet normalization internally.

    This lets the FW attack operate in [0, 1] pixel space (matching the
    original paper's clip_min=0, clip_max=1) while the underlying model
    receives properly normalized inputs.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model
        # Standard ImageNet normalization
        self.register_buffer(
            'mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            'std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )

    def forward(self, x):
        # x is in [0, 1] — normalize to ImageNet stats
        x_normalized = (x - self.mean) / self.std
        return self.model(x_normalized)


# =============================================================================
# Data preparation — port of generate_data() from test_attack.py
# =============================================================================

def filter_correct_predictions(model, images, labels, device, batch_size=50):
    """
    Filter out images that the model already misclassifies.
    Only keep correctly classified images — same as the original:

        cl = classifier(sess, model)
        eval_origin = cl.classify(x, y)
        legal_ind = [ind for ind in range(len(eval_origin)) if eval_origin[ind]]

    Args:
        model:  the wrapped model
        images: [N, C, H, W] tensor in [0, 1]
        labels: [N] integer labels
        device: torch device

    Returns:
        filtered_images: [M, C, H, W] correctly classified images
        filtered_labels: [M] their labels
    """
    model.eval()
    correct_mask = []

    with torch.no_grad():
        for i in range(0, len(images), batch_size):
            batch_imgs = images[i:i + batch_size].to(device)
            batch_labs = labels[i:i + batch_size].to(device)
            logits = model(batch_imgs)
            preds = torch.argmax(logits, dim=1)
            correct_mask.append(preds == batch_labs)

    correct_mask = torch.cat(correct_mask).cpu()
    legal_ind = correct_mask.nonzero(as_tuple=True)[0]

    filtered_images = images[legal_ind]
    filtered_labels = labels[legal_ind]

    print(f"Correctly classified: {len(filtered_images)} / {len(images)}")

    return filtered_images, filtered_labels


def generate_target_labels(labels, num_classes, targeted=True, seed=42):
    """
    Generate target labels for the attack.

    Port of generate_data() target generation from test_attack.py:
        For targeted + ImageNet:
            seq = random.sample(range(1, 1001), num_attacks)
        For untargeted:
            targets = true labels

    Args:
        labels:      [N] true integer labels
        num_classes: number of classes in the model
        targeted:    whether we're doing a targeted attack

    Returns:
        targets: [N] target labels
    """
    if targeted:
        random.seed(seed)
        targets = []
        for i in range(len(labels)):
            true_label = labels[i].item()
            # Pick a random class different from the true label
            # Original: seq = random.sample(range(1, 1001), num_attacks)
            target = random.choice([j for j in range(num_classes) if j != true_label])
            targets.append(target)
        targets = torch.tensor(targets, dtype=torch.long)
    else:
        # Untargeted: target = true label (attack tries to move away from it)
        targets = labels.clone()

    return targets


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Frank-Wolfe White-Box Adversarial Attack (PyTorch port)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Attack parameters — same defaults as original test_attack.py
    parser.add_argument('--att_lr', default=0.01, type=float,
                        help='attack learning rate (step size)')
    parser.add_argument('--order', default="inf",
                        help='attack norm order: "inf" or "2"')
    parser.add_argument('--batch', default=1, type=int,
                        help='batch size for attack')
    parser.add_argument('--num_samples', default=100, type=int,
                        help='number of images to attack')
    parser.add_argument('--eps', default=0.05, type=float,
                        help='perturbation budget (epsilon)')
    parser.add_argument('--att_iter', default=1000, type=int,
                        help='max number of attack iterations')
    parser.add_argument('--targeted', default=1, type=int,
                        help='1 for targeted, 0 for untargeted')
    parser.add_argument('--beta1', default=0.99, type=float,
                        help='momentum parameter for FW')

    # Data & model
    parser.add_argument('--data_dir', required=True, type=str,
                        help='path to ImageNet val folder (ImageFolder format)')
    parser.add_argument('--output', default='fw_attack_results.pt', type=str,
                        help='output .pt file path')
    parser.add_argument('--image_size', default=224, type=int,
                        help='image size (224 for ResNet)')

    args = parser.parse_args()
    print(args)

    # -------------------------------------------------------------------------
    # Device selection
    # -------------------------------------------------------------------------
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    print(f"Using device: {device}")

    # -------------------------------------------------------------------------
    # Load model — pre-trained ResNet50 from torchvision
    # -------------------------------------------------------------------------
    print("Loading model...")
    base_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    base_model.eval()
    model = NormalizedModel(base_model)
    model = model.to(device)
    model.eval()

    num_classes = 1000  # ImageNet
    print("ResNet50 model loaded")

    # -------------------------------------------------------------------------
    # Load data
    # -------------------------------------------------------------------------
    print("Loading data...")
    images, labels, dataset = load_imagenet_subset(
        data_dir=args.data_dir,
        num_samples=args.num_samples,
        image_size=args.image_size,
    )

    # Remap labels if using a subset (e.g., imagenette with 10 classes)
    # to match the torchvision ResNet50 class indices (0-999).
    # ImageFolder assigns labels 0..N-1 based on sorted folder names.
    # We need to map these back to the actual ImageNet class indices.
    class_to_idx = dataset.class_to_idx  # e.g. {'n01440764': 0, ...}

    # Try to figure out if folder names are ImageNet synset IDs (nXXXXXXXX)
    # and map to the correct torchvision class index.
    # torchvision ResNet50 uses the same ordering as the sorted synset list.
    # ImageFolder also sorts, so if the data_dir contains all 1000 classes,
    # the mapping is identity. For subsets, we need to remap.
    sample_class_name = list(class_to_idx.keys())[0]
    is_synset_format = sample_class_name.startswith('n') and len(sample_class_name) == 9

    if is_synset_format:
        # We're dealing with ImageNet synset IDs.
        # Get the full ImageNet class ordering from torchvision
        # torchvision sorts synset IDs alphabetically, same as ImageFolder
        # So ImageFolder label 0 → first synset alphabetically, etc.
        # But if we only have a SUBSET of classes, ImageFolder label 0 is the
        # first synset in OUR subset, not necessarily the first in full ImageNet.
        # We need to get the mapping from the model's perspective.

        # Load the full sorted synset list (this is how torchvision orders them)
        full_synsets = sorted(os.listdir(args.data_dir))
        # Check if the folder has all 1000 classes
        imagenet_meta = models.ResNet50_Weights.IMAGENET1K_V1.meta
        categories = imagenet_meta.get("categories", None)

        # The simplest approach: get predictions for one image per class and see.
        # But actually, if the user uses the full ImageNet val set, the labels
        # will be correct (0-999 mapping). If they use imagenette, the labels
        # (0-9) won't match the model's expected (0-999).
        #
        # Solution: we use the ImageFolder's class_to_idx, and we know that
        # the torchvision model expects synsets in the same alphabetical order.
        # So we just need to find the index of each synset in the full sorted
        # synset list of ImageNet-1K.

        # For datasets with synset-named folders, we can compute the correct index
        # by looking at how this synset would rank among all 1000 synsets.
        # But we don't have the full list here easily.
        #
        # Alternative: use the weights meta information.
        # Actually, the simplest robust solution: just check model predictions
        # against the data and remap if needed.

        # Let's take a practical approach:
        # If the number of classes == 1000, labels are already correct.
        # If it's a subset, we need to remap.
        num_data_classes = len(class_to_idx)
        if num_data_classes < 1000:
            print(f"Detected {num_data_classes}-class subset. Attempting label remapping...")
            # Get all 1000 synset IDs in sorted order (torchvision convention)
            # We can get this from ILSVRC2012 meta, but since we might not have
            # the full dataset, let's use a different approach.
            # We'll manually find each synset's position using wnid_to_idx mapping.
            try:
                # torchvision stores the class-to-idx in sorted order of wnids
                # So we need the global sorted position of each of our synsets
                # among all 1000 ImageNet synsets.
                # Since we can't easily get all 1000 without the full dataset,
                # we'll use the IMAGENET1K_V1 meta categories list.
                # The categories list is ordered to match index 0..999.
                # But it contains human-readable names, not synset IDs.
                #
                # Simplest solution: get the synset ordering from a known source.
                # PyTorch/torchvision uses this ordering:
                # https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt
                #
                # WORKAROUND: Run inference on one sample per class to figure out
                # the model's expected label for each folder.
                print("Remapping labels by running inference on one sample per class...")
                class_remap = {}
                with torch.no_grad():
                    for folder_label in range(num_data_classes):
                        # Find first image with this label
                        idx = (labels == folder_label).nonzero(as_tuple=True)[0]
                        if len(idx) == 0:
                            continue
                        sample = images[idx[0]].unsqueeze(0).to(device)
                        logit = model(sample)
                        pred = torch.argmax(logit, dim=1).item()
                        # Use the model's predicted class as the true class
                        # (assuming most images are correctly classified)
                        class_remap[folder_label] = pred

                # Verify: check if multiple folder labels map to same model label
                mapped_values = list(class_remap.values())
                if len(set(mapped_values)) == len(mapped_values):
                    # All unique — good mapping
                    remapped_labels = torch.tensor(
                        [class_remap[l.item()] for l in labels], dtype=torch.long
                    )
                    labels = remapped_labels
                    print(f"Label remapping successful: {class_remap}")
                else:
                    print("WARNING: Label remapping produced duplicates. "
                          "Using original labels — accuracy may be affected. "
                          "Consider using the full ImageNet validation set.")
            except Exception as e:
                print(f"WARNING: Label remapping failed: {e}")
                print("Using original labels — accuracy may be affected.")

    # -------------------------------------------------------------------------
    # Filter correctly classified images
    # Port of: eval_origin = cl.classify(x, y) / legal_ind = [...]
    # -------------------------------------------------------------------------
    print("Filtering correctly classified images...")
    images, labels = filter_correct_predictions(
        model, images, labels, device, batch_size=args.batch
    )

    if len(images) == 0:
        print("ERROR: No correctly classified images found. Check data or labels.")
        exit(1)

    # -------------------------------------------------------------------------
    # Generate target labels
    # Port of: generate_data(..., targeted=True, is_imagenet=True)
    # -------------------------------------------------------------------------
    TARGETED = args.targeted == 1
    ORDER = 2 if args.order == "2" else np.inf

    targets = generate_target_labels(labels, num_classes, targeted=TARGETED)
    print(f"Attack mode: {'targeted' if TARGETED else 'untargeted'}")
    print(f"Norm order: L{args.order}")
    print(f"Epsilon: {args.eps}")
    print(f"Inputs shape: {images.shape}")

    # -------------------------------------------------------------------------
    # Create FW attack instance
    # Port of: attack = FW(sess, model, ...)
    # -------------------------------------------------------------------------
    attack = FW(
        model=model,
        device=device,
        batch_size=args.batch,
        eps=args.eps,
        lr=args.att_lr,
        att_iter=args.att_iter,
        targeted=TARGETED,
        order=ORDER,
        beta1=args.beta1,
    )

    # -------------------------------------------------------------------------
    # Run attack batch-by-batch
    # Port of: the main loop in test_attack.py
    # -------------------------------------------------------------------------
    total_iter = 0
    total_succ = 0
    adv_list = []
    stop_time_list = []
    stop_iter_list = []
    finished_list = []

    total_batch = int(np.ceil(len(images) / args.batch))

    timestart = time.time()
    for i in range(total_batch):
        start = i * args.batch
        end = min((i + 1) * args.batch, len(images))

        batch_images = images[start:end].to(device)
        batch_targets = targets[start:end].to(device)

        # Original: attack.attack(inputs[ind], targets[ind], data_ori=inputs[ind])
        adv_b, stop_time_b, stop_iter_b, finished_b = attack.attack(
            batch_images, batch_targets, data_ori=batch_images
        )

        # Move back to CPU for collection
        adv_list.append(adv_b.cpu())
        stop_time_list.append(stop_time_b.cpu())
        stop_iter_list.append(stop_iter_b.cpu())
        finished_list.append(finished_b.cpu())

        total_iter += stop_iter_b.sum().item()
        total_succ += finished_b.sum().item()

        # Original: print('batch: ', i + 1, ...)
        print('batch: ', i + 1, ' avg iter: ', total_iter / (i + 1),
              'total succ: ', total_succ)
        print('===========================')

    timeend = time.time()
    print("Took", timeend - timestart, "seconds to run", len(images), "samples.")

    # -------------------------------------------------------------------------
    # Aggregate results
    # -------------------------------------------------------------------------
    adv = torch.cat(adv_list, dim=0)
    stop_time_all = torch.cat(stop_time_list, dim=0)
    stop_iter_all = torch.cat(stop_iter_list, dim=0)
    finished = torch.cat(finished_list, dim=0)

    # -------------------------------------------------------------------------
    # Compute distortion statistics — port of the final stats in test_attack.py
    # -------------------------------------------------------------------------
    l2_dists = []
    linf_dists = []
    for i in range(len(adv)):
        l2_sample = torch.sqrt(torch.sum((adv[i] - images[i]) ** 2)).item()
        linf_sample = torch.max(torch.abs(adv[i] - images[i])).item()
        if finished[i]:
            l2_dists.append(l2_sample)
            linf_dists.append(linf_sample)

    l2_dists = np.array(l2_dists)
    linf_dists = np.array(linf_dists)

    print("======================================")
    print("Total L2 distortion: ", np.mean(l2_dists) if len(l2_dists) > 0 else "N/A")
    print("Total Linf distortion: ", np.mean(linf_dists) if len(linf_dists) > 0 else "N/A")
    print("Mean Time: ", stop_time_all.mean().item())
    print("Mean Iter: ", stop_iter_all.mean().item())
    print("Succ Rate: ", finished.float().mean().item())

    # -------------------------------------------------------------------------
    # Save results as .pt tensors (NO PNG — it destroys adversarial noise)
    # -------------------------------------------------------------------------
    results = {
        'adv_images': adv,                      # [N, C, H, W] adversarial images in [0, 1]
        'orig_images': images.cpu(),             # [N, C, H, W] original clean images in [0, 1]
        'orig_labels': labels.cpu(),             # [N] true class labels
        'target_labels': targets.cpu(),          # [N] target labels used for attack
        'success_mask': finished,                # [N] bool: True if attack succeeded
        'perturbations': (adv - images).cpu(),   # [N, C, H, W] raw perturbation delta
        'stop_time': stop_time_all,              # [N] per-sample attack time
        'stop_iter': stop_iter_all,              # [N] per-sample iteration count
        'attack_config': {
            'eps': args.eps,
            'order': args.order,
            'att_lr': args.att_lr,
            'att_iter': args.att_iter,
            'targeted': TARGETED,
            'beta1': args.beta1,
            'model': 'resnet50',
            'image_size': args.image_size,
        },
        'stats': {
            'l2_mean': float(np.mean(l2_dists)) if len(l2_dists) > 0 else None,
            'linf_mean': float(np.mean(linf_dists)) if len(linf_dists) > 0 else None,
            'succ_rate': float(finished.float().mean().item()),
            'total_time': timeend - timestart,
        }
    }

    torch.save(results, args.output)
    print(f"\nResults saved to {args.output}")
    print(f"  adv_images:    {results['adv_images'].shape}")
    print(f"  orig_images:   {results['orig_images'].shape}")
    print(f"  perturbations: {results['perturbations'].shape}")
    print(f"  success_mask:  {results['success_mask'].shape} "
          f"({results['success_mask'].sum().item()} / {len(results['success_mask'])} succeeded)")

    # Also save summary as text
    summary_txt = (
        f"L2 distortion: {results['stats']['l2_mean']} "
        f"Linf distortion: {results['stats']['linf_mean']} "
        f"Mean Time: {stop_time_all.mean().item()} "
        f"Total Time: {timeend - timestart} "
        f"Mean Iter: {stop_iter_all.mean().item()} "
        f"Succ Rate: {finished.float().mean().item()}"
    )
    summary_path = args.output.replace('.pt', '_summary.txt')
    with open(summary_path, 'w') as f:
        json.dump(summary_txt, f)
    print(f"Summary saved to {summary_path}")
