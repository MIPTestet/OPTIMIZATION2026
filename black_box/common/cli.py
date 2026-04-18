"""
File: black_box/common/cli.py — Shared argparse + logging setup.
"""

import argparse
import logging
import sys

import numpy as np
import torch


def add_common_bb_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data_dir", required=True, type=str,
                        help="Path to Imagenette/ImageNet val folder (ImageFolder format).")
    parser.add_argument("--output", required=True, type=str,
                        help="Output .pt file path.")
    parser.add_argument("--num_samples", default=50, type=int)
    parser.add_argument("--seed", default=42, type=int)

    parser.add_argument("--bb_model", default="inception_v3", type=str,
                        choices=["inception_v3", "resnet50"],
                        help="Target model for the black-box attack.")

    # Attack params
    parser.add_argument("--eps", default=0.05, type=float)
    parser.add_argument("--att_iter", default=1000, type=int)
    parser.add_argument("--att_lr", default=0.01, type=float)
    parser.add_argument("--grad_est_batch_size", default=25, type=int)
    parser.add_argument("--delta", default=0.01, type=float)
    parser.add_argument("--q_limit", default=50000, type=int)
    parser.add_argument("--beta1", default=0.99, type=float)
    parser.add_argument("--sensing_type", default="gaussian",
                        choices=["gaussian", "sphere"])
    parser.add_argument("--order", default="inf", choices=["inf", "2"])
    parser.add_argument("--targeted", default=0, type=int, choices=[0, 1])

    # Logging
    parser.add_argument("--log_every", default=50, type=int,
                        help="Log attack progress every N iterations (0 = never).")
    parser.add_argument("--quiet", action="store_true",
                        help="Hide per-iteration attack logs (tqdm + final summary still shown).")


def resolve_order(arg_order: str):
    return np.inf if arg_order == "inf" else 2


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def setup_logging(quiet: bool) -> None:
    level = logging.WARNING if quiet else logging.INFO
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-5s | %(message)s",
                          datefmt="%H:%M:%S")
    )
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
    # Always show INFO from our own package, even in quiet mode, so the summary
    # banner is visible.
    logging.getLogger("black_box").setLevel(logging.INFO)


def banner(title: str, lines: list) -> str:
    sep = "=" * 72
    body = "\n".join(f"  {ln}" for ln in lines)
    return f"{sep}\n  {title}\n{sep}\n{body}\n{sep}"


def device_label(device: torch.device) -> str:
    if device.type == "cuda":
        try:
            return f"cuda:{torch.cuda.current_device()} ({torch.cuda.get_device_name()})"
        except Exception:
            return "cuda"
    return str(device)
