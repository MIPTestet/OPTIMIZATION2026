"""
scripts/run_loss_vs_iter.py — Experiment: Loss vs Iteration.

Runs BOTH the baseline (cold-start) and hybrid (WB warm-start) Frank-Wolfe
black-box attacks on a specified target model, using the same filtered dataset.
Records per-iteration loss averaged across all dataset images and saves the
raw results for later plotting.

Usage (from project root):
    python3 scripts/run_loss_vs_iter.py --config configs/experiment_inception.yaml
    python3 scripts/run_loss_vs_iter.py --config configs/experiment_vit.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on sys.path (so `from data import ...` works
# regardless of where the script is invoked).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
from black_box.common.config import Config, load_config, to_yaml
from black_box.common.fw_white import FW, norm_ball_proj_inner
from black_box.common.models import build_model, num_classes_of
from black_box.common.pipeline import (
    filter_correct_by_both,
    generate_target_labels,
    remap_subset_labels,
)
from black_box.common.runner import bb_config_from, run_bb_loop

logger = logging.getLogger("experiment.loss_vs_iter")


# =========================================================================== #
# Helpers
# =========================================================================== #


def parse_args():
    parser = argparse.ArgumentParser(
        description="Experiment: Loss vs Iteration — baseline vs hybrid FW BB attack",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    add_config_args(parser)
    return parser.parse_args()


def run_white_box_stage(surrogate_model, images, targets, *, device, cfg, order):
    """Run the WB FW attack on the surrogate model batch-by-batch.
    Returns (x_wb, wb_success, wb_eps_used) — all on CPU."""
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
        cfg.surrogate_model.backend,
        cfg.surrogate_model.name,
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
        time.time() - t0,
        int(wb_success.sum().item()),
        N,
    )
    return x_wb, wb_success, wb_eps


# =========================================================================== #
# Main
# =========================================================================== #


def main():
    args = parse_args()
    cfg = load_config(args.config, args.set_overrides)

    if args.print_config:
        print(to_yaml(cfg))
        return

    setup_logging(cfg.runtime.quiet)
    device = pick_device()
    order = resolve_order(cfg.attack.order)

    # --- Load models -------------------------------------------------------
    target_model, image_size = build_model(cfg.target_model, device)
    surrogate_model, _ = build_model(cfg.surrogate_model, device)

    wb_eps = cfg.white_box.eps if cfg.white_box.eps is not None else cfg.attack.eps
    logger.info(
        banner(
            f"EXPERIMENT: Loss vs Iteration "
            f"({cfg.surrogate_model.name} WB → {cfg.target_model.name} BB)",
            [
                f"Surrogate: {cfg.surrogate_model.backend}/{cfg.surrogate_model.name}",
                f"Target:    {cfg.target_model.backend}/{cfg.target_model.name}  "
                f"(image_size={image_size})",
                f"Targeted: {cfg.attack.targeted}   Norm: L{cfg.attack.order}   "
                f"Eps: {cfg.attack.eps}  (WB eps: {wb_eps})",
                f"Samples: {cfg.runtime.num_samples}   BB iter max: {cfg.attack.att_iter}   "
                f"Q-limit: {cfg.attack.q_limit}",
                f"WB iter: {cfg.white_box.iter}  WB lr: {cfg.white_box.lr}  "
                f"WB beta1: {cfg.white_box.beta1}",
                f"grad_est_batch_size={cfg.attack.grad_est_batch_size}  "
                f"delta={cfg.attack.delta}  beta1={cfg.attack.beta1}",
                f"Device: {device_label(device)}",
                f"Results dir: {cfg.paths.results_dir}",
            ],
        )
    )

    # --- Load & prepare data -----------------------------------------------
    images, labels, dataset = load_imagenet_subset(
        data_dir=cfg.paths.data_dir,
        num_samples=cfg.runtime.num_samples,
        image_size=image_size,
        seed=cfg.runtime.seed,
    )
    labels = remap_subset_labels(target_model, images, labels, dataset, device)

    # Filter by BOTH models — ensures fair comparison on the same subset.
    images, labels = filter_correct_by_both(
        surrogate_model, target_model, images, labels, device, batch_size=16,
    )
    logger.info("Correctly classified by BOTH models: %d", len(images))
    if len(images) == 0:
        raise RuntimeError("No samples classified correctly by both models.")

    num_classes = num_classes_of(target_model)
    targets = generate_target_labels(
        labels,
        num_classes=num_classes,
        targeted=cfg.attack.targeted,
        seed=cfg.runtime.seed,
    )

    results_dir = Path(cfg.paths.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    write_config_snapshot(to_yaml(cfg), str(results_dir), "experiment")

    # ====================================================================== #
    # PHASE 1: Baseline (cold-start Black-Box)
    # ====================================================================== #
    logger.info("=" * 72)
    logger.info("PHASE 1 / 2 : Baseline (cold-start Black-Box)")
    logger.info("=" * 72)

    baseline_path = results_dir / cfg.paths.baseline_pt
    baseline_results = run_bb_loop(
        model=target_model,
        device=device,
        images=images,
        x_start=images.clone(),
        targets=targets,
        orig_labels=labels,
        cfg=bb_config_from(cfg),
        output_path=str(baseline_path),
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

    # ====================================================================== #
    # PHASE 2: Hybrid (WB warm-start → Black-Box)
    # ====================================================================== #
    logger.info("=" * 72)
    logger.info("PHASE 2 / 2 : Hybrid (WB warm-start → Black-Box)")
    logger.info("=" * 72)

    x_wb, wb_success, wb_eps_used = run_white_box_stage(
        surrogate_model, images, targets, device=device, cfg=cfg, order=order,
    )

    # Project x_wb into the BB epsilon-ball around the original images.
    delta = norm_ball_proj_inner(x_wb - images, order, cfg.attack.eps)
    x_start = (images + delta).clamp(0, 1)

    # Free GPU memory — surrogate is no longer needed.
    del surrogate_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    hybrid_path = results_dir / cfg.paths.hybrid_pt
    hybrid_results = run_bb_loop(
        model=target_model,
        device=device,
        images=images,
        x_start=x_start,
        targets=targets,
        orig_labels=labels,
        cfg=bb_config_from(cfg),
        output_path=str(hybrid_path),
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
        },
    )

    # ====================================================================== #
    # Save averaged loss curves for later plotting
    # ====================================================================== #
    avg_loss_baseline = baseline_results["loss_per_iter"].nanmean(dim=0)
    avg_loss_hybrid = hybrid_results["loss_per_iter"].nanmean(dim=0)

    loss_curves = {
        "avg_loss_baseline": avg_loss_baseline,
        "avg_loss_hybrid": avg_loss_hybrid,
        "iterations": torch.arange(1, cfg.attack.att_iter + 1),
        "num_samples": len(images),
        "config_yaml": to_yaml(cfg),
    }
    curves_path = results_dir / "loss_curves.pt"
    torch.save(loss_curves, curves_path)

    logger.info("=" * 72)
    logger.info("EXPERIMENT COMPLETE")
    logger.info("  Baseline results → %s", baseline_path)
    logger.info("  Hybrid results   → %s", hybrid_path)
    logger.info("  Loss curves      → %s", curves_path)
    logger.info("=" * 72)


if __name__ == "__main__":
    main()
