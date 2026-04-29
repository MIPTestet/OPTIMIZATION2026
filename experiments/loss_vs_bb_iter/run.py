import os
import sys
import torch
import numpy as np
import subprocess
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from black_box.common.config import load_config, hybrid_output, baseline_output

def _nanmean_over_samples(curve_nt: torch.Tensor) -> np.ndarray:
    return torch.nanmean(curve_nt, dim=0).cpu().numpy()

def _mean_over_samples(bool_nt: torch.Tensor) -> np.ndarray:
    return bool_nt.float().mean(dim=0).cpu().numpy()

def main():
    config_path = "experiments/loss_vs_bb_iter/config.yaml"
    cfg = load_config(config_path)
    
    torch.manual_seed(cfg.runtime.seed)
    np.random.seed(cfg.runtime.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.runtime.seed)
    
    print("Running Experiment 5: Loss and Success Rate vs Black-Box Iterations")
    print("Running Baseline...")
    cmd_base = [
        "python3", "-m", "black_box.baseline.main",
        "--config", config_path
    ]
    subprocess.run(cmd_base, capture_output=True, check=True)
    
    print("Running Hybrid...")
    cmd_hyb = [
        "python3", "-m", "black_box.hybrid.main",
        "--config", config_path
    ]
    subprocess.run(cmd_hyb, capture_output=True, check=True)
    
    res_base = torch.load(baseline_output(cfg), map_location="cpu", weights_only=False)
    res_hyb = torch.load(hybrid_output(cfg), map_location="cpu", weights_only=False)

    loss_base = _nanmean_over_samples(res_base["loss_per_iter"])
    loss_hyb = _nanmean_over_samples(res_hyb["loss_per_iter"])
    
    sr_base = _mean_over_samples(res_base["success_per_iter"]) * 100
    sr_hyb = _mean_over_samples(res_hyb["success_per_iter"]) * 100

    t_base = np.arange(1, len(loss_base) + 1)
    t_hyb = np.arange(1, len(loss_hyb) + 1)

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Loss Plot
    ax1.plot(t_base, loss_base, label='Baseline', linewidth=2, color='tab:blue')
    ax1.plot(t_hyb, loss_hyb, label='Hybrid', linewidth=2, color='tab:orange')
    ax1.set_xlabel("Black-Box iteration")
    ax1.set_ylabel("Mean attack loss (cross-entropy)")
    ax1.set_title("Attack loss vs BB iterations")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Success Rate Plot
    ax2.plot(t_base, sr_base, label='Baseline', linewidth=2, color='tab:blue')
    ax2.plot(t_hyb, sr_hyb, label='Hybrid', linewidth=2, color='tab:orange')
    ax2.set_xlabel("Black-Box iteration")
    ax2.set_ylabel("% Successful attacks (cumulative)")
    ax2.set_title("Attack success rate vs BB iterations")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    fig.tight_layout()
    out_path = Path("experiments/loss_vs_bb_iter/loss_vs_bb_iter.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nExperiment finished. Plot saved to {out_path}")

if __name__ == "__main__":
    main()
