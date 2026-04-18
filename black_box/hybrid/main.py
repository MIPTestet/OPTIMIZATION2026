"""
File: black_box/hybrid/main.py — White-Box surrogate -> noise -> FW Black-Box.

Pipeline:
    ori  ->  FW White-Box on surrogate (ResNet50)  ->  x_wb = ori + delta_wb
          [optional: extra uniform noise if --extra_noise 1]
          ->  FW Black-Box on target (Inception v3) starting from x_wb  ->  adv

The "noise" between the two stages is the perturbation delta_wb produced by
the surrogate WB attack (no extra random noise is added by default). The
hypothesis: because delta_wb already pushes the image near the surrogate's
decision boundary, transferability leaks some of that displacement to the
target model, reducing the number of BB iterations / queries required.

Run:
    python -m black_box.hybrid.main --data_dir imagenette2-320/val \
           --num_samples 50 --output hybrid.pt
"""

import argparse
import logging
import time

import numpy as np
import torch

from data import load_imagenet_subset
from black_box.common.cli import (
    add_common_bb_args,
    banner,
    device_label,
    pick_device,
    resolve_order,
    setup_logging,
)
from black_box.common.fw_white import FW, norm_ball_proj_inner
from black_box.common.models import build_model
from black_box.common.pipeline import (
    filter_correct_by_both,
    generate_target_labels,
    remap_subset_labels,
)
from black_box.common.runner import BBConfig, run_bb_loop

logger = logging.getLogger("black_box.hybrid")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Hybrid pipeline: surrogate White-Box -> target Black-Box",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_bb_args(parser)
    parser.add_argument("--wb_model", default="resnet50", type=str,
                        choices=["resnet50", "inception_v3"])
    parser.add_argument("--wb_iter", default=20, type=int)
    parser.add_argument("--wb_lr", default=0.1, type=float)
    parser.add_argument("--wb_eps", default=None, type=float,
                        help="WB epsilon. Defaults to --eps.")
    parser.add_argument("--wb_beta1", default=0.99, type=float)
    parser.add_argument("--wb_batch", default=8, type=int,
                        help="Batch size for the WB stage (BB still runs per-sample).")
    parser.add_argument("--extra_noise", default=0, type=int, choices=[0, 1],
                        help="If 1, add uniform U(-eps, eps) noise after WB (off by default).")
    return parser.parse_args()


def _run_white_box(surrogate_model, images, targets, *, device, args, order):
    """Run the WB attack batch-by-batch on the surrogate model. Returns x_wb
    on CPU with the same shape as images."""
    wb_eps = args.wb_eps if args.wb_eps is not None else args.eps
    wb = FW(
        model=surrogate_model,
        device=device,
        att_iter=args.wb_iter,
        batch_size=args.wb_batch,
        order=order,
        eps=wb_eps,
        targeted=bool(args.targeted),
        lr=args.wb_lr,
        beta1=args.wb_beta1,
    )
    N = len(images)
    x_wb = torch.empty_like(images)
    wb_success = torch.zeros(N, dtype=torch.bool)

    logger.info("--- WB stage on surrogate (%s) ---", args.wb_model)
    t0 = time.time()
    for start in range(0, N, args.wb_batch):
        end = min(start + args.wb_batch, N)
        batch_images = images[start:end].to(device)
        batch_targets = targets[start:end].to(device)
        adv_b, _stop_time, _stop_iter, finished_b = wb.attack(
            batch_images, batch_targets, data_ori=batch_images,
        )
        x_wb[start:end] = adv_b.detach().cpu()
        wb_success[start:end] = finished_b.cpu()
    logger.info("WB done in %.1fs | WB success %d/%d",
                time.time() - t0, int(wb_success.sum().item()), N)
    return x_wb, wb_success, wb_eps


def _add_optional_uniform_noise(x_wb, images, eps, order):
    """Small uniform exploration noise bounded by eps in the chosen norm.
    Kept behind --extra_noise=1 — by default the WB perturbation itself *is*
    the noise passed to the BB stage."""
    delta = x_wb - images
    noise = (torch.rand_like(images) * 2 - 1) * eps
    delta = delta + noise
    delta = norm_ball_proj_inner(delta, order, eps)
    return (images + delta).clamp(0, 1)


def main():
    args = parse_args()
    setup_logging(args.quiet)
    device = pick_device()
    order = resolve_order(args.order)

    target_model, image_size = build_model(args.bb_model, device)
    surrogate_model, _ = build_model(args.wb_model, device)

    wb_eps = args.wb_eps if args.wb_eps is not None else args.eps
    logger.info(banner(
        f"PIPELINE: hybrid ({args.wb_model} WB -> {args.bb_model} BB)",
        [
            f"Targeted: {bool(args.targeted)}   Norm: L{args.order}   Eps: {args.eps}  (WB eps: {wb_eps})",
            f"Samples: {args.num_samples}   BB iter max: {args.att_iter}   Q-limit: {args.q_limit}",
            f"WB iter: {args.wb_iter}  WB lr: {args.wb_lr}  WB beta1: {args.wb_beta1}",
            f"grad_est_batch_size={args.grad_est_batch_size}  delta={args.delta}  beta1={args.beta1}",
            f"Extra noise: {'uniform' if args.extra_noise else 'off'}",
            f"Device: {device_label(device)}",
            f"Output: {args.output}",
        ],
    ))

    # -- Data. We load at the target model's native size so BB runs at its
    # preferred resolution; the surrogate handles the same tensor via its own
    # adaptive-pooling backbone. Labels are remapped for the target model.
    images, labels, dataset = load_imagenet_subset(
        data_dir=args.data_dir,
        num_samples=args.num_samples,
        image_size=image_size,
        seed=args.seed,
    )
    labels = remap_subset_labels(target_model, images, labels, dataset, device)

    images, labels = filter_correct_by_both(
        surrogate_model, target_model, images, labels, device, batch_size=16,
    )
    logger.info("Correctly classified by BOTH models: %d", len(images))
    if len(images) == 0:
        raise RuntimeError("No samples classified correctly by both models.")

    targets = generate_target_labels(
        labels, num_classes=1000, targeted=bool(args.targeted), seed=args.seed,
    )

    # -- WB stage: surrogate produces the pre-perturbed image x_wb.
    x_wb, wb_success, wb_eps_used = _run_white_box(
        surrogate_model, images, targets, device=device, args=args, order=order,
    )

    if args.extra_noise:
        logger.info("Adding uniform exploration noise (eps=%.4f)", args.eps)
        x_wb = _add_optional_uniform_noise(x_wb, images, args.eps, order)

    # x_wb must respect the BB eps-ball around images too. The WB used wb_eps
    # which by default equals args.eps so this is a no-op, but if the user
    # passed a larger wb_eps we clamp back to args.eps before starting BB.
    delta = norm_ball_proj_inner(x_wb - images, order, args.eps)
    x_start = (images + delta).clamp(0, 1)

    # Release surrogate — frees GPU memory during the long BB loop.
    del surrogate_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    cfg = BBConfig(
        eps=args.eps,
        order=order,
        att_iter=args.att_iter,
        att_lr=args.att_lr,
        grad_est_batch_size=args.grad_est_batch_size,
        delta=args.delta,
        q_limit=args.q_limit,
        beta1=args.beta1,
        sensing_type=args.sensing_type,
        targeted=bool(args.targeted),
        log_every=args.log_every,
    )

    run_bb_loop(
        model=target_model,
        device=device,
        images=images,
        x_start=x_start,
        targets=targets,
        orig_labels=labels,
        cfg=cfg,
        output_path=args.output,
        pipeline_name="hybrid",
        extra_meta={
            "bb_model": args.bb_model,
            "wb_model": args.wb_model,
            "image_size": image_size,
            "wb_iter": args.wb_iter,
            "wb_lr": args.wb_lr,
            "wb_eps": wb_eps_used,
            "wb_success_rate": float(wb_success.float().mean().item()),
            "extra_noise": bool(args.extra_noise),
            "x_wb": x_wb,
        },
    )


if __name__ == "__main__":
    main()
