"""
File: black_box/baseline/main.py — Pure Frank-Wolfe Black-Box baseline.

Pipeline: Original Imagenette image -> FW Black-Box Attack -> Adversarial.
The BB attack starts from the clean image (cold start).

Run:
    python -m black_box.baseline.main --data_dir imagenette2-320/val \
           --num_samples 50 --output baseline.pt
"""

import argparse
import logging

from data import load_imagenet_subset
from black_box.common.cli import (
    add_common_bb_args,
    banner,
    device_label,
    pick_device,
    resolve_order,
    setup_logging,
)
from black_box.common.models import build_model
from black_box.common.pipeline import (
    filter_correct_predictions,
    generate_target_labels,
    remap_subset_labels,
)
from black_box.common.runner import BBConfig, run_bb_loop

logger = logging.getLogger("black_box.baseline")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Frank-Wolfe Black-Box baseline on Imagenette",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_common_bb_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    setup_logging(args.quiet)
    device = pick_device()

    target_model, image_size = build_model(args.bb_model, device)
    order = resolve_order(args.order)

    logger.info(banner(
        "PIPELINE: baseline (pure FW Black-Box)",
        [
            f"Target model: {args.bb_model}  (image_size={image_size})",
            f"Targeted: {bool(args.targeted)}   Norm: L{args.order}   Eps: {args.eps}",
            f"Samples: {args.num_samples}   BB iter max: {args.att_iter}   Q-limit: {args.q_limit}",
            f"grad_est_batch_size={args.grad_est_batch_size}  delta={args.delta}  beta1={args.beta1}",
            f"Device: {device_label(device)}",
            f"Output: {args.output}",
        ],
    ))

    # -- Data
    images, labels, dataset = load_imagenet_subset(
        data_dir=args.data_dir,
        num_samples=args.num_samples,
        image_size=image_size,
        seed=args.seed,
    )
    labels = remap_subset_labels(target_model, images, labels, dataset, device)
    images, labels, _ = filter_correct_predictions(
        target_model, images, labels, device, batch_size=16,
    )
    logger.info("Correctly classified by target model: %d", len(images))
    if len(images) == 0:
        raise RuntimeError("No correctly classified samples to attack.")

    targets = generate_target_labels(
        labels, num_classes=1000, targeted=bool(args.targeted), seed=args.seed,
    )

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
        x_start=images.clone(),   # baseline: cold start
        targets=targets,
        orig_labels=labels,
        cfg=cfg,
        output_path=args.output,
        pipeline_name="baseline",
        extra_meta={"bb_model": args.bb_model, "image_size": image_size},
    )


if __name__ == "__main__":
    main()
