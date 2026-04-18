"""
File: black_box/eval/plot.py — Post-hoc plots for baseline vs hybrid.

All visualisation happens here, strictly after both pipelines have finished
running (to avoid any CPU overhead during the attacks themselves).

Produces in the --out directory:
  * success_vs_iter.png      (required by the task spec)
  * loss_vs_iter.png         (required by the task spec)
  * success_vs_queries.png   (fair query-complexity comparison)
  * distortion_hist.png      (L_inf / L_2 distribution over successful attacks)
  * examples_baseline.png    (sample grid: original | adv | |delta|*10)
  * examples_hybrid.png      (sample grid: original | x_wb | adv | |delta|*10)
  * summary.txt / summary.json

Usage:
    # Config-driven (preferred — derives paths from the same YAML used for
    # the attack runs, so you can't point at the wrong .pt by accident):
    python -m black_box.eval.plot --config configs/smoke.yaml

    # Ad-hoc (bypass config and pass .pt files directly):
    python -m black_box.eval.plot --baseline baseline.pt --hybrid hybrid.pt \\
                                  --out plots/
"""

import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless rendering — no GUI, no CPU spent on display
import matplotlib.pyplot as plt
import numpy as np
import torch

from black_box.common.config import baseline_output, hybrid_output, load_config, plots_dir

logger = logging.getLogger("black_box.eval")


LABEL_BASELINE = "Pure FW Black-Box"
LABEL_HYBRID = "White-Box + Noise + FW Black-Box"


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--config", type=str, default=None,
                   help="YAML config; derives --baseline/--hybrid/--out from paths.* "
                        "(same config used for the attack runs).")
    p.add_argument("--set", dest="set_overrides", action="append", default=[],
                   metavar="KEY=VALUE",
                   help="Override config values (same syntax as the attack scripts).")
    p.add_argument("--baseline", type=str, default=None,
                   help="Path to baseline .pt (overrides the config).")
    p.add_argument("--hybrid", type=str, default=None,
                   help="Path to hybrid .pt (overrides the config).")
    p.add_argument("--out", type=str, default=None,
                   help="Output directory for plots (overrides the config).")
    p.add_argument("--examples", default=6, type=int,
                   help="Number of sample rows in examples_*.png.")
    return p.parse_args()


def _resolve_paths(args) -> tuple[Path, Path, Path]:
    """Merge --config + explicit overrides into (baseline_pt, hybrid_pt, out_dir)."""
    base = hyb = out = None
    if args.config:
        cfg = load_config(args.config, args.set_overrides)
        base = baseline_output(cfg)
        hyb = hybrid_output(cfg)
        out = plots_dir(cfg)
    if args.baseline:
        base = Path(args.baseline)
    if args.hybrid:
        hyb = Path(args.hybrid)
    if args.out:
        out = Path(args.out)
    if base is None or hyb is None or out is None:
        raise SystemExit(
            "Need either --config or all of --baseline/--hybrid/--out "
            "(or --config with individual overrides)."
        )
    out.mkdir(parents=True, exist_ok=True)
    return base, hyb, out


def _nanmean_over_samples(curve_nt: torch.Tensor) -> np.ndarray:
    """curve_nt: [N, T] float, may contain NaN (never recorded)."""
    return torch.nanmean(curve_nt, dim=0).cpu().numpy()


def _mean_over_samples(bool_nt: torch.Tensor) -> np.ndarray:
    return bool_nt.float().mean(dim=0).cpu().numpy()


def _plot_success_vs_iter(base, hyb, out_dir: Path):
    sr_base = _mean_over_samples(base["success_per_iter"]) * 100
    sr_hyb = _mean_over_samples(hyb["success_per_iter"]) * 100
    t_base = np.arange(1, len(sr_base) + 1)
    t_hyb = np.arange(1, len(sr_hyb) + 1)

    plt.figure(figsize=(7, 4.5))
    plt.plot(t_base, sr_base, label=LABEL_BASELINE, linewidth=2)
    plt.plot(t_hyb, sr_hyb, label=LABEL_HYBRID, linewidth=2)
    plt.xlabel("Black-Box iteration")
    plt.ylabel("% Successful attacks (cumulative)")
    plt.title("Attack success rate vs iterations")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    p = out_dir / "success_vs_iter.png"
    plt.savefig(p, dpi=150)
    plt.close()
    logger.info("wrote %s", p)


def _plot_loss_vs_iter(base, hyb, out_dir: Path):
    loss_base = _nanmean_over_samples(base["loss_per_iter"])
    loss_hyb = _nanmean_over_samples(hyb["loss_per_iter"])
    t_base = np.arange(1, len(loss_base) + 1)
    t_hyb = np.arange(1, len(loss_hyb) + 1)

    plt.figure(figsize=(7, 4.5))
    plt.plot(t_base, loss_base, label=LABEL_BASELINE, linewidth=2)
    plt.plot(t_hyb, loss_hyb, label=LABEL_HYBRID, linewidth=2)
    plt.xlabel("Black-Box iteration")
    plt.ylabel("Mean attack loss (cross-entropy)")
    plt.title("Attack loss vs iterations")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    p = out_dir / "loss_vs_iter.png"
    plt.savefig(p, dpi=150)
    plt.close()
    logger.info("wrote %s", p)


def _success_vs_queries(bundle, grid):
    """Interpolate cumulative success rate over a shared query grid."""
    q = bundle["query_per_iter"].cpu().numpy()    # [N, T]
    s = bundle["success_per_iter"].cpu().numpy()  # [N, T] bool cumulative
    N = q.shape[0]
    out = np.zeros((N, len(grid)))
    for i in range(N):
        qi = q[i]
        si = s[i].astype(np.float32)
        # last recorded value at index t is carried after finalize, so just
        # use np.searchsorted to jump into the right place on grid.
        idx = np.searchsorted(qi, grid, side="right") - 1
        idx = np.clip(idx, 0, len(qi) - 1)
        out[i] = si[idx]
    return out.mean(axis=0) * 100


def _plot_success_vs_queries(base, hyb, out_dir: Path):
    max_q = int(max(
        base["query_per_iter"].max().item(),
        hyb["query_per_iter"].max().item(),
        1,
    ))
    grid = np.linspace(0, max_q, num=200, dtype=np.int64)
    sr_base = _success_vs_queries(base, grid)
    sr_hyb = _success_vs_queries(hyb, grid)

    plt.figure(figsize=(7, 4.5))
    plt.plot(grid, sr_base, label=LABEL_BASELINE, linewidth=2)
    plt.plot(grid, sr_hyb, label=LABEL_HYBRID, linewidth=2)
    plt.xlabel("Cumulative model queries")
    plt.ylabel("% Successful attacks")
    plt.title("Attack success rate vs query budget")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    p = out_dir / "success_vs_queries.png"
    plt.savefig(p, dpi=150)
    plt.close()
    logger.info("wrote %s", p)


def _distortions(bundle):
    adv = bundle["adv_images"]
    ori = bundle["orig_images"]
    delta = (adv - ori).flatten(1)
    linf = delta.abs().max(dim=1).values
    l2 = delta.pow(2).sum(dim=1).sqrt()
    mask = bundle["success_mask"].bool()
    return linf[mask].cpu().numpy(), l2[mask].cpu().numpy()


def _plot_distortion_hist(base, hyb, out_dir: Path):
    linf_b, l2_b = _distortions(base)
    linf_h, l2_h = _distortions(hyb)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, (arr_b, arr_h, title) in zip(
        axes,
        [
            (linf_b, linf_h, "L_inf distortion (successful attacks)"),
            (l2_b, l2_h, "L_2 distortion (successful attacks)"),
        ],
    ):
        if len(arr_b) == 0 and len(arr_h) == 0:
            ax.text(0.5, 0.5, "no successes", ha="center", va="center",
                    transform=ax.transAxes)
            ax.set_title(title)
            continue
        bins = 20
        if len(arr_b):
            ax.hist(arr_b, bins=bins, alpha=0.55, label=LABEL_BASELINE)
        if len(arr_h):
            ax.hist(arr_h, bins=bins, alpha=0.55, label=LABEL_HYBRID)
        ax.set_title(title)
        ax.set_xlabel("Distortion")
        ax.set_ylabel("# successful samples")
        ax.grid(True, alpha=0.3)
        ax.legend()
    plt.tight_layout()
    p = out_dir / "distortion_hist.png"
    plt.savefig(p, dpi=150)
    plt.close()
    logger.info("wrote %s", p)


def _to_img(t: torch.Tensor) -> np.ndarray:
    """CHW float [0,1] tensor -> HWC uint8 numpy for imshow."""
    x = t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return x


def _plot_examples(bundle, out_dir: Path, name: str, n: int, include_xwb: bool):
    mask = bundle["success_mask"].bool()
    idx = mask.nonzero(as_tuple=True)[0]
    if len(idx) == 0:
        idx = torch.arange(min(n, len(bundle["adv_images"])))
    idx = idx[:n]

    ori = bundle["orig_images"][idx]
    adv = bundle["adv_images"][idx]
    delta = (adv - ori).abs().clamp(0, 1)
    delta_amp = (delta * 10).clamp(0, 1)

    if include_xwb and "meta" in bundle and "x_wb" in bundle["meta"]:
        x_wb = bundle["meta"]["x_wb"][idx]
        rows = [("original", ori), ("x_wb (after WB)", x_wb),
                ("adversarial (BB)", adv), ("|delta|*10", delta_amp)]
    else:
        rows = [("original", ori), ("adversarial", adv), ("|delta|*10", delta_amp)]

    ncols = len(idx)
    nrows = len(rows)
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.8 * ncols, 1.8 * nrows))
    if nrows == 1:
        axes = np.array([axes])
    if ncols == 1:
        axes = axes.reshape(nrows, 1)

    for r, (label, imgs) in enumerate(rows):
        for c in range(ncols):
            ax = axes[r, c]
            ax.imshow(_to_img(imgs[c]))
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(label, fontsize=9)
            if r == 0:
                ax.set_title(f"sample {int(idx[c].item())}", fontsize=8)
    plt.tight_layout()
    p = out_dir / name
    plt.savefig(p, dpi=150)
    plt.close()
    logger.info("wrote %s", p)


def _render_summary(base, hyb) -> dict:
    def _stats(b):
        s = b["stats"]
        return {
            "success_rate": s["success_rate"],
            "num_success": s["num_success"],
            "num_samples": s["num_samples"],
            "mean_iter_success": s["mean_iter_success"],
            "mean_query_success": s["mean_query_success"],
            "mean_linf_success": s["mean_linf_success"],
            "mean_l2_success": s["mean_l2_success"],
            "wall_clock_sec": s["wall_clock_sec"],
        }

    return {"baseline": _stats(base), "hybrid": _stats(hyb)}


def _format_table(summary: dict) -> str:
    b, h = summary["baseline"], summary["hybrid"]

    def row(label, fmt, kb, kh):
        return f"{label:<28} | {fmt.format(b[kb]):>10} | {fmt.format(h[kh]):>10}"

    lines = [
        f"{'Metric':<28} | {'Baseline':>10} | {'Hybrid':>10}",
        "-" * 56,
        row("Success rate",           "{:.3f}", "success_rate", "success_rate"),
        f"{'  (succ / total)':<28} | "
        f"{b['num_success']:>4}/{b['num_samples']:<5} | "
        f"{h['num_success']:>4}/{h['num_samples']:<5}",
        row("Mean iter (succ)",       "{:.1f}", "mean_iter_success", "mean_iter_success"),
        row("Mean queries (succ)",    "{:.1f}", "mean_query_success", "mean_query_success"),
        row("Mean L_inf (succ)",      "{:.4f}", "mean_linf_success", "mean_linf_success"),
        row("Mean L_2   (succ)",      "{:.4f}", "mean_l2_success", "mean_l2_success"),
        row("Wall clock (sec)",       "{:.1f}", "wall_clock_sec", "wall_clock_sec"),
    ]
    return "\n".join(lines)


def main():
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-5s | %(message)s",
        datefmt="%H:%M:%S",
    )
    baseline_pt, hybrid_pt, out_dir = _resolve_paths(args)

    logger.info("loading %s", baseline_pt)
    base = torch.load(baseline_pt, map_location="cpu", weights_only=False)
    logger.info("loading %s", hybrid_pt)
    hyb = torch.load(hybrid_pt, map_location="cpu", weights_only=False)

    _plot_success_vs_iter(base, hyb, out_dir)
    _plot_loss_vs_iter(base, hyb, out_dir)
    _plot_success_vs_queries(base, hyb, out_dir)
    _plot_distortion_hist(base, hyb, out_dir)

    n_ex = max(1, min(args.examples, int(base["success_mask"].sum().item()) or args.examples))
    _plot_examples(base, out_dir, "examples_baseline.png", n_ex, include_xwb=False)
    n_ex_h = max(1, min(args.examples, int(hyb["success_mask"].sum().item()) or args.examples))
    _plot_examples(hyb, out_dir, "examples_hybrid.png", n_ex_h, include_xwb=True)

    summary = _render_summary(base, hyb)
    table = _format_table(summary)
    print(table)
    (out_dir / "summary.txt").write_text(table + "\n")
    with (out_dir / "summary.json").open("w") as fh:
        json.dump(summary, fh, indent=2)
    logger.info("wrote %s / %s", out_dir / "summary.txt", out_dir / "summary.json")


if __name__ == "__main__":
    main()
