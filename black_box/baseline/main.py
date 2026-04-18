"""
File: black_box/baseline/main.py — Pure Frank-Wolfe Black-Box baseline.

Pipeline: Original Imagenette image -> FW Black-Box Attack -> Adversarial.
The BB attack starts from the clean image (cold start). All knobs live in a
YAML config; see configs/smoke.yaml for an example.

Run:
    python -m black_box.baseline.main --config configs/smoke.yaml
    python -m black_box.baseline.main --config configs/full_untargeted.yaml \\
        --set runtime.num_samples=10 --set attack.att_iter=500
"""

from __future__ import annotations

import argparse
import logging

from data import load_imagenet_subset

from black_box.common.cli import (
    add_config_args,
    banner,
    device_label,
    pick_device,
    setup_logging,
    write_config_snapshot,
)
from black_box.common.config import baseline_output, load_config, to_yaml
from black_box.common.models import build_model, num_classes_of
from black_box.common.pipeline import (
    filter_correct_predictions,
    generate_target_labels,
    remap_subset_labels,
)
from black_box.common.runner import bb_config_from, run_bb_loop

logger = logging.getLogger("black_box.baseline")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Frank-Wolfe Black-Box baseline on Imagenette",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_config_args(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config, args.set_overrides)

    if args.print_config:
        print(to_yaml(cfg))
        return

    setup_logging(cfg.runtime.quiet)
    device = pick_device()

    target_model, image_size = build_model(cfg.target_model, device)

    logger.info(banner(
        "PIPELINE: baseline (pure FW Black-Box)",
        [
            f"Target model: {cfg.target_model.backend}/{cfg.target_model.name}  (image_size={image_size})",
            f"Targeted: {cfg.attack.targeted}   Norm: L{cfg.attack.order}   Eps: {cfg.attack.eps}",
            f"Samples: {cfg.runtime.num_samples}   BB iter max: {cfg.attack.att_iter}   Q-limit: {cfg.attack.q_limit}",
            f"grad_est_batch_size={cfg.attack.grad_est_batch_size}  delta={cfg.attack.delta}  beta1={cfg.attack.beta1}",
            f"Device: {device_label(device)}",
            f"Results dir: {cfg.paths.results_dir}",
        ],
    ))

    images, labels, dataset = load_imagenet_subset(
        data_dir=cfg.paths.data_dir,
        num_samples=cfg.runtime.num_samples,
        image_size=image_size,
        seed=cfg.runtime.seed,
    )
    labels = remap_subset_labels(target_model, images, labels, dataset, device)
    images, labels, _ = filter_correct_predictions(
        target_model, images, labels, device, batch_size=16,
    )
    logger.info("Correctly classified by target model: %d", len(images))
    if len(images) == 0:
        raise RuntimeError("No correctly classified samples to attack.")

    num_classes = num_classes_of(target_model)
    targets = generate_target_labels(
        labels, num_classes=num_classes, targeted=cfg.attack.targeted, seed=cfg.runtime.seed,
    )

    output_path = baseline_output(cfg)
    write_config_snapshot(to_yaml(cfg), cfg.paths.results_dir, "baseline")

    run_bb_loop(
        model=target_model,
        device=device,
        images=images,
        x_start=images.clone(),
        targets=targets,
        orig_labels=labels,
        cfg=bb_config_from(cfg),
        output_path=str(output_path),
        pipeline_name="baseline",
        extra_meta={
            "target_model": {
                "backend": cfg.target_model.backend,
                "name": cfg.target_model.name,
            },
            "image_size": image_size,
            "num_classes": num_classes,
        },
    )


if __name__ == "__main__":
    main()
