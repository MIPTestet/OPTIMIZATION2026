"""
File: black_box/hybrid/main.py — White-Box surrogate -> noise -> FW Black-Box.

Pipeline:
    ori  ->  FW White-Box on surrogate (e.g. ResNet50)  ->  x_wb = ori + delta_wb
          [optional: extra uniform noise if hybrid.extra_noise=true]
          ->  FW Black-Box on target (e.g. Inception v3) starting from x_wb  ->  adv

The "noise" between the two stages is the perturbation delta_wb produced by
the surrogate WB attack (no extra random noise is added by default). The
hypothesis: because delta_wb already pushes the image near the surrogate's
decision boundary, transferability leaks some of that displacement to the
target model, reducing the number of BB iterations / queries required.

All knobs live in a YAML config; see configs/smoke.yaml for an example.

Run:
    python -m black_box.hybrid.main --config configs/smoke.yaml
"""

from __future__ import annotations

import argparse
import logging
import time

import torch

from data import load_imagenet_subset

from black_box.common.cli import (
    add_config_args,
    banner,
    device_label,
    pick_device,
    resolve_order,
    setup_logging,
    write_config_snapshot,
)
from black_box.common.config import Config, hybrid_output, load_config, to_yaml
from black_box.common.fw_white import FW, norm_ball_proj_inner
from black_box.common.models import build_model, num_classes_of
from black_box.common.pipeline import (
    filter_correct_by_both,
    generate_target_labels,
    remap_subset_labels,
)
from black_box.common.runner import bb_config_from, run_bb_loop

logger = logging.getLogger("black_box.hybrid")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Hybrid pipeline: surrogate White-Box -> target Black-Box",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_config_args(parser)
    return parser.parse_args()


def _run_white_box(
    surrogate_model,
    images: torch.Tensor,
    targets: torch.Tensor,
    *,
    device: torch.device,
    cfg: Config,
    order,
):
    """Run the WB attack batch-by-batch on the surrogate model. Returns x_wb
    on CPU with the same shape as images."""
    wb_eps = cfg.white_box.eps if cfg.white_box.eps is not None else cfg.attack.eps
    wb = FW(
        model=surrogate_model,
        device=device,
        att_iter=cfg.white_box.iter,
        batch_size=cfg.white_box.batch,
        order=order,
        eps=wb_eps,
        targeted=cfg.attack.targeted,
        lr=cfg.white_box.lr,
        beta1=cfg.white_box.beta1,
    )
    N = len(images)
    x_wb = torch.empty_like(images)
    wb_success = torch.zeros(N, dtype=torch.bool)

    logger.info(
        "--- WB stage on surrogate (%s/%s) ---",
        cfg.surrogate_model.backend, cfg.surrogate_model.name,
    )
    t0 = time.time()
    for start in range(0, N, cfg.white_box.batch):
        end = min(start + cfg.white_box.batch, N)
        batch_images = images[start:end].to(device)
        batch_targets = targets[start:end].to(device)
        adv_b, _stop_time, _stop_iter, finished_b = wb.attack(
            batch_images, batch_targets, data_ori=batch_images,
        )
        x_wb[start:end] = adv_b.detach().cpu()
        wb_success[start:end] = finished_b.cpu()
    logger.info(
        "WB done in %.1fs | WB success %d/%d",
        time.time() - t0, int(wb_success.sum().item()), N,
    )
    return x_wb, wb_success, wb_eps


def _add_optional_uniform_noise(
    x_wb: torch.Tensor, images: torch.Tensor, eps: float, order,
) -> torch.Tensor:
    """Small uniform exploration noise bounded by eps in the chosen norm.
    Behind hybrid.extra_noise=true — by default the WB perturbation itself *is*
    the noise passed to the BB stage."""
    delta = x_wb - images
    noise = (torch.rand_like(images) * 2 - 1) * eps
    delta = delta + noise
    delta = norm_ball_proj_inner(delta, order, eps)
    return (images + delta).clamp(0, 1)


def main():
    args = parse_args()
    cfg = load_config(args.config, args.set_overrides)

    if args.print_config:
        print(to_yaml(cfg))
        return

    setup_logging(cfg.runtime.quiet)
    device = pick_device()
    order = resolve_order(cfg.attack.order)

    target_model, image_size = build_model(cfg.target_model, device)
    surrogate_model, _ = build_model(cfg.surrogate_model, device)

    wb_eps = cfg.white_box.eps if cfg.white_box.eps is not None else cfg.attack.eps
    logger.info(banner(
        f"PIPELINE: hybrid ({cfg.surrogate_model.name} WB -> {cfg.target_model.name} BB)",
        [
            f"Surrogate: {cfg.surrogate_model.backend}/{cfg.surrogate_model.name}",
            f"Target:    {cfg.target_model.backend}/{cfg.target_model.name}  (image_size={image_size})",
            f"Targeted: {cfg.attack.targeted}   Norm: L{cfg.attack.order}   Eps: {cfg.attack.eps}  (WB eps: {wb_eps})",
            f"Samples: {cfg.runtime.num_samples}   BB iter max: {cfg.attack.att_iter}   Q-limit: {cfg.attack.q_limit}",
            f"WB iter: {cfg.white_box.iter}  WB lr: {cfg.white_box.lr}  WB beta1: {cfg.white_box.beta1}",
            f"grad_est_batch_size={cfg.attack.grad_est_batch_size}  delta={cfg.attack.delta}  beta1={cfg.attack.beta1}",
            f"Extra noise: {'uniform' if cfg.hybrid.extra_noise else 'off'}",
            f"Device: {device_label(device)}",
            f"Results dir: {cfg.paths.results_dir}",
        ],
    ))

    # Load at the target model's native size; the surrogate handles the same
    # tensor via its own adaptive-pooling backbone (or HF image processor).
    images, labels, dataset = load_imagenet_subset(
        data_dir=cfg.paths.data_dir,
        num_samples=cfg.runtime.num_samples,
        image_size=image_size,
        seed=cfg.runtime.seed,
    )
    labels = remap_subset_labels(target_model, images, labels, dataset, device)

    images, labels = filter_correct_by_both(
        surrogate_model, target_model, images, labels, device, batch_size=16,
    )
    logger.info("Correctly classified by BOTH models: %d", len(images))
    if len(images) == 0:
        raise RuntimeError("No samples classified correctly by both models.")

    num_classes = num_classes_of(target_model)
    targets = generate_target_labels(
        labels, num_classes=num_classes, targeted=cfg.attack.targeted, seed=cfg.runtime.seed,
    )

    x_wb, wb_success, wb_eps_used = _run_white_box(
        surrogate_model, images, targets, device=device, cfg=cfg, order=order,
    )

    if cfg.hybrid.extra_noise:
        logger.info("Adding uniform exploration noise (eps=%.4f)", cfg.attack.eps)
        x_wb = _add_optional_uniform_noise(x_wb, images, cfg.attack.eps, order)

    # Project x_wb back into the BB eps-ball around images. If wb_eps == eps
    # this is a no-op; if wb_eps was larger (e.g. wider surrogate exploration)
    # we clamp back to the BB budget before starting BB.
    delta = norm_ball_proj_inner(x_wb - images, order, cfg.attack.eps)
    x_start = (images + delta).clamp(0, 1)

    # Release surrogate — frees GPU memory during the long BB loop.
    del surrogate_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    output_path = hybrid_output(cfg)
    write_config_snapshot(to_yaml(cfg), cfg.paths.results_dir, "hybrid")

    run_bb_loop(
        model=target_model,
        device=device,
        images=images,
        x_start=x_start,
        targets=targets,
        orig_labels=labels,
        cfg=bb_config_from(cfg),
        output_path=str(output_path),
        pipeline_name="hybrid",
        extra_meta={
            "target_model": {
                "backend": cfg.target_model.backend,
                "name": cfg.target_model.name,
            },
            "surrogate_model": {
                "backend": cfg.surrogate_model.backend,
                "name": cfg.surrogate_model.name,
            },
            "image_size": image_size,
            "num_classes": num_classes,
            "wb_iter": cfg.white_box.iter,
            "wb_lr": cfg.white_box.lr,
            "wb_eps": wb_eps_used,
            "wb_beta1": cfg.white_box.beta1,
            "wb_success_rate": float(wb_success.float().mean().item()),
            "extra_noise": cfg.hybrid.extra_noise,
            "x_wb": x_wb,
        },
    )


if __name__ == "__main__":
    main()
