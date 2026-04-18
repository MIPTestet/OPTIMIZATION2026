"""
File: black_box/common/runner.py — Shared evaluation loop for BB attacks.

Both baseline and hybrid scripts end up doing the same thing once x_start is
determined: loop over samples, run FrankWolfeBlackBoxAttack per sample,
aggregate per-iteration tensors and persist a .pt + .jsonl.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm

from .cli import resolve_order
from .config import Config
from .fw_black import FrankWolfeBlackBoxAttack

logger = logging.getLogger(__name__)


@dataclass
class BBConfig:
    eps: float
    order: float
    att_iter: int
    att_lr: float
    grad_est_batch_size: int
    delta: float
    q_limit: int
    beta1: float
    sensing_type: str
    targeted: bool
    log_every: int


def bb_config_from(cfg: Config) -> "BBConfig":
    return BBConfig(
        eps=cfg.attack.eps,
        order=resolve_order(cfg.attack.order),
        att_iter=cfg.attack.att_iter,
        att_lr=cfg.attack.att_lr,
        grad_est_batch_size=cfg.attack.grad_est_batch_size,
        delta=cfg.attack.delta,
        q_limit=cfg.attack.q_limit,
        beta1=cfg.attack.beta1,
        sensing_type=cfg.attack.sensing_type,
        targeted=cfg.attack.targeted,
        log_every=cfg.runtime.log_every,
    )


def run_bb_loop(
    *,
    model,
    device: torch.device,
    images: torch.Tensor,          # [N, C, H, W] original clean, on CPU
    x_start: torch.Tensor,         # [N, C, H, W] warm-start (== images for baseline)
    targets: torch.Tensor,         # [N]
    orig_labels: torch.Tensor,     # [N]
    cfg: BBConfig,
    output_path: str,
    pipeline_name: str,
    extra_meta: Optional[dict] = None,
):
    """
    Execute the black-box FW attack on every sample and persist results.
    Returns the results dict (also saved to disk as a torch .pt).
    """
    N = images.shape[0]
    attack = FrankWolfeBlackBoxAttack(
        model=model,
        device=device,
        att_iter=cfg.att_iter,
        grad_est_batch_size=cfg.grad_est_batch_size,
        order=cfg.order,
        eps=cfg.eps,
        targeted=cfg.targeted,
        lr=cfg.att_lr,
        delta=cfg.delta,
        sensing_type=cfg.sensing_type,
        q_limit=cfg.q_limit,
        beta1=cfg.beta1,
        log_every=cfg.log_every,
    )

    adv_all = torch.empty_like(images)
    stop_query = torch.zeros(N, dtype=torch.long)
    stop_iter = torch.zeros(N, dtype=torch.long)
    stop_time = torch.zeros(N, dtype=torch.float)
    finished = torch.zeros(N, dtype=torch.bool)
    loss_per_iter = torch.full((N, cfg.att_iter), float("nan"))
    success_per_iter = torch.zeros((N, cfg.att_iter), dtype=torch.bool)
    query_per_iter = torch.zeros((N, cfg.att_iter), dtype=torch.long)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path = output_path.with_suffix(output_path.suffix + ".log.jsonl")

    t_start_wall = time.time()
    with log_path.open("w") as log_fh, tqdm(total=N, desc=f"BB/{pipeline_name}", unit="img") as pbar:
        succ_count = 0
        iter_sum = 0
        query_sum = 0
        for i in range(N):
            x = x_start[i : i + 1].to(device)
            ori = images[i : i + 1].to(device)
            y = targets[i : i + 1].to(device)
            sample_tag = f"{i+1}/{N}"

            out = attack.attack(x, y, ori, sample_tag=sample_tag)

            adv_all[i] = out["adv"][0].cpu()
            stop_query[i] = out["stop_query"][0]
            stop_iter[i] = out["stop_iter"][0]
            stop_time[i] = out["stop_time"][0]
            finished[i] = out["finished_mask"][0]
            loss_per_iter[i] = out["loss_per_iter"][0].cpu()
            success_per_iter[i] = out["success_per_iter"][0].cpu()
            query_per_iter[i] = out["query_per_iter"][0].cpu()

            succ_count += int(finished[i].item())
            iter_sum += int(stop_iter[i].item())
            query_sum += int(stop_query[i].item())

            delta = (adv_all[i] - images[i])
            l_inf = float(delta.abs().max().item())
            l_2 = float(delta.pow(2).sum().sqrt().item())

            rec = {
                "event": "sample",
                "sample_id": i,
                "orig_label": int(orig_labels[i].item()),
                "target_label": int(targets[i].item()),
                "success": bool(finished[i].item()),
                "stop_iter": int(stop_iter[i].item()),
                "stop_query": int(stop_query[i].item()),
                "final_loss": float(loss_per_iter[i, max(0, int(stop_iter[i].item()) - 1)].item())
                if int(stop_iter[i].item()) > 0 else None,
                "l_inf": l_inf,
                "l_2": l_2,
                "time_sec": float(stop_time[i].item()),
            }
            log_fh.write(json.dumps(rec) + "\n")
            log_fh.flush()

            pbar.update(1)
            pbar.set_postfix(
                succ=f"{succ_count}/{i+1}",
                avg_iter=iter_sum // max(1, i + 1),
                avg_q=query_sum // max(1, i + 1),
            )

        wall_clock = time.time() - t_start_wall

        # Summary stats over successful samples.
        succ_mask = finished.bool()
        if succ_mask.any():
            mean_iter_succ = float(stop_iter[succ_mask].float().mean().item())
            mean_q_succ = float(stop_query[succ_mask].float().mean().item())
            delta_all = adv_all - images
            linf_succ = delta_all[succ_mask].abs().flatten(1).max(dim=1).values
            l2_succ = delta_all[succ_mask].flatten(1).pow(2).sum(dim=1).sqrt()
            mean_linf = float(linf_succ.mean().item())
            mean_l2 = float(l2_succ.mean().item())
        else:
            mean_iter_succ = mean_q_succ = mean_linf = mean_l2 = float("nan")

        summary = {
            "event": "summary",
            "pipeline": pipeline_name,
            "num_samples": N,
            "num_success": int(succ_mask.sum().item()),
            "success_rate": float(succ_mask.float().mean().item()),
            "mean_iter_success": mean_iter_succ,
            "mean_query_success": mean_q_succ,
            "mean_linf_success": mean_linf,
            "mean_l2_success": mean_l2,
            "wall_clock_sec": wall_clock,
        }
        log_fh.write(json.dumps(summary) + "\n")

    # --- Final summary banner to stdout ---
    logger.info("=" * 72)
    logger.info("SUMMARY (%s)", pipeline_name)
    logger.info("Success rate:      %d / %d (%.1f%%)",
                summary["num_success"], N, 100 * summary["success_rate"])
    logger.info("Mean iter (succ):  %.1f", mean_iter_succ)
    logger.info("Mean queries (succ): %.1f", mean_q_succ)
    logger.info("Mean L_inf (succ): %.4f", mean_linf)
    logger.info("Mean L_2   (succ): %.4f", mean_l2)
    logger.info("Wall clock:        %.1f s", wall_clock)
    logger.info("=" * 72)

    results = {
        "pipeline": pipeline_name,
        "adv_images": adv_all,
        "orig_images": images,
        "orig_labels": orig_labels,
        "target_labels": targets,
        "x_start": x_start,
        "success_mask": finished,
        "perturbations": adv_all - images,
        "stop_query": stop_query,
        "stop_iter": stop_iter,
        "stop_time": stop_time,
        "loss_per_iter": loss_per_iter,
        "success_per_iter": success_per_iter,
        "query_per_iter": query_per_iter,
        "attack_config": {
            "eps": cfg.eps,
            "order": "inf" if cfg.order == np.inf else str(cfg.order),
            "att_iter": cfg.att_iter,
            "att_lr": cfg.att_lr,
            "grad_est_batch_size": cfg.grad_est_batch_size,
            "delta": cfg.delta,
            "q_limit": cfg.q_limit,
            "beta1": cfg.beta1,
            "sensing_type": cfg.sensing_type,
            "targeted": cfg.targeted,
        },
        "stats": summary,
    }
    if extra_meta:
        results["meta"] = extra_meta

    torch.save(results, output_path)
    logger.info("Saved results → %s", output_path)
    logger.info("Saved per-sample JSONL → %s", log_path)
    return results
