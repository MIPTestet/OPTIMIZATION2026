"""
File: black_box/common/cli.py — Common argparse, logging and device setup.

All pipeline scripts use the same --config / --set / --print-config interface.
Individual attack parameters live in the YAML config, not on the CLI.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import torch


def add_config_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config", required=True, type=str,
        help="Path to YAML config file (see configs/ for examples).",
    )
    parser.add_argument(
        "--set", dest="set_overrides", action="append", default=[],
        metavar="KEY=VALUE",
        help="Override config values, repeatable. Use dotted keys, e.g. "
             "--set runtime.num_samples=10 --set attack.att_iter=500.",
    )
    parser.add_argument(
        "--print-config", action="store_true",
        help="Print resolved config (YAML) and exit.",
    )


def resolve_order(arg_order: str):
    arg_order = str(arg_order).lower()
    if arg_order == "inf":
        return np.inf
    if arg_order == "2":
        return 2
    raise ValueError(f"Unsupported order: {arg_order!r}; expected 'inf' or '2'.")


def pick_device() -> torch.device:
    """Select device AFTER CUDA_VISIBLE_DEVICES is applied by load_config()."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def setup_logging(quiet: bool) -> None:
    level = logging.WARNING if quiet else logging.INFO
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-5s | %(message)s",
            datefmt="%H:%M:%S",
        )
    )
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
    # Always surface INFO-level messages from our package so the summary
    # banner is visible even in --quiet mode.
    logging.getLogger("black_box").setLevel(logging.INFO)


def device_label(device: torch.device) -> str:
    if device.type == "cuda":
        try:
            idx = torch.cuda.current_device()
            name = torch.cuda.get_device_name(idx)
            return f"cuda:{idx} ({name})"
        except Exception:
            return "cuda"
    return str(device)


def banner(title: str, lines: list) -> str:
    sep = "=" * 72
    body = "\n".join(f"  {ln}" for ln in lines)
    return f"{sep}\n  {title}\n{sep}\n{body}\n{sep}"


def write_config_snapshot(cfg_yaml: str, results_dir: str, name: str) -> None:
    """Dump the resolved config next to results so runs are reproducible."""
    d = Path(results_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.config.yaml").write_text(cfg_yaml)
