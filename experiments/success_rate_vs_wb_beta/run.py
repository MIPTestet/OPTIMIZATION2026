import csv
import sys
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from black_box.common.config import baseline_output, hybrid_output, load_config


def write_summary_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    config_path = "experiments/success_rate_vs_wb_beta/config.yaml"
    cfg = load_config(config_path)

    torch.manual_seed(cfg.runtime.seed)
    np.random.seed(cfg.runtime.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.runtime.seed)

    wb_betas = [0.4, 0.433, 0.466, 0.5, 0.533, 0.566, 0.6]
    hybrid_srs = []
    summary_rows = []

    print("Running Baseline (pure BB) once for reference...")
    cmd_base = [
        sys.executable, "-m", "black_box.baseline.main",
        "--config", config_path,
    ]
    subprocess.run(cmd_base, check=True)
    res_base = torch.load(
        baseline_output(cfg), map_location="cpu", weights_only=False
    )
    baseline_sr = float(res_base["success_mask"].float().mean().item()) * 100.0

    print(f"Running WB beta sweep over values {wb_betas}")
    for beta in tqdm(wb_betas, desc="Experiment Progress", unit="run"):
        cmd = [
            sys.executable, "-m", "black_box.hybrid.main",
            "--config", config_path,
            "--set", f"white_box.beta1={beta}",
        ]
        subprocess.run(cmd, check=True)
        res_hyb = torch.load(
            hybrid_output(cfg), map_location="cpu", weights_only=False
        )

        hybrid_sr = float(res_hyb["success_mask"].float().mean().item()) * 100.0
        hybrid_srs.append(hybrid_sr)
        summary_rows.append({
            "white_box.beta": beta,
            "baseline_success_rate": baseline_sr,
            "hybrid_success_rate": hybrid_sr,
        })

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(
        wb_betas,
        [baseline_sr] * len(wb_betas),
        linestyle="--",
        label="Baseline (No WB)",
        color="tab:blue",
        linewidth=2,
    )
    ax.plot(
        wb_betas,
        hybrid_srs,
        marker="o",
        label="Hybrid (With WB)",
        color="tab:orange",
        linewidth=2,
    )
    ax.set_xlabel("White-Box Beta")
    ax.set_ylabel("Black-Box Success Rate (%)")
    ax.set_title("BB Success Rate vs WB Beta")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    out_dir = Path("experiments/success_rate_vs_wb_beta")
    out_path = out_dir / "success_rate_vs_wb_beta.png"
    plt.savefig(out_path, dpi=150)
    write_summary_csv(out_dir / "summary.csv", summary_rows)
    print(f"\nExperiment finished. Plot saved to {out_path}")


if __name__ == "__main__":
    main()
