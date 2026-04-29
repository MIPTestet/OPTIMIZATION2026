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

def main():
    config_path = "experiments/loss_vs_wb_beta/config.yaml"
    cfg = load_config(config_path)
    
    torch.manual_seed(cfg.runtime.seed)
    np.random.seed(cfg.runtime.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.runtime.seed)
    
    wb_betas = [0.0, 0.5, 0.7, 0.9, 0.99]
    hybrid_losses = []
    hybrid_srs = []

    print("Running Baseline (pure BB) once for reference...")
    cmd_base = [
        "python3", "-m", "black_box.baseline.main",
        "--config", config_path
    ]
    subprocess.run(cmd_base, capture_output=True, check=True)
    res_base = torch.load(baseline_output(cfg), map_location="cpu", weights_only=False)
    baseline_loss = float(res_base["loss_per_iter"].nanmean(dim=0).cpu().numpy()[-1])
    baseline_sr = float(res_base["success_mask"].float().mean().item()) * 100

    print(f"Running Experiment 2: Loss & SR vs WB Beta over values {wb_betas}")
    for beta in tqdm(wb_betas, desc="Experiment Progress", unit="run"):
        cmd = [
            "python3", "-m", "black_box.hybrid.main",
            "--config", config_path,
            "--set", f"white_box.beta1={beta}"
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        res_hyb = torch.load(hybrid_output(cfg), map_location="cpu", weights_only=False)
        
        loss_curve = res_hyb["loss_per_iter"].nanmean(dim=0).cpu().numpy()
        hybrid_losses.append(float(loss_curve[-1]))
        hybrid_srs.append(float(res_hyb["success_mask"].float().mean().item()) * 100)

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Loss Plot
    ax1.plot(wb_betas, [baseline_loss]*len(wb_betas), linestyle='--', label='Baseline', color='tab:blue', linewidth=2)
    ax1.plot(wb_betas, hybrid_losses, marker='o', label='Hybrid', color='tab:orange', linewidth=2)
    ax1.set_xlabel('White-Box Beta')
    ax1.set_ylabel('Black-Box Final Loss')
    ax1.set_title('BB Final Loss vs WB Beta')
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Success Rate Plot
    ax2.plot(wb_betas, [baseline_sr]*len(wb_betas), linestyle='--', label='Baseline', color='tab:blue', linewidth=2)
    ax2.plot(wb_betas, hybrid_srs, marker='o', label='Hybrid', color='tab:orange', linewidth=2)
    ax2.set_xlabel('White-Box Beta')
    ax2.set_ylabel('Black-Box Success Rate (%)')
    ax2.set_title('BB Success Rate vs WB Beta')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    fig.tight_layout()
    out_path = Path("experiments/loss_vs_wb_beta/loss_vs_wb_beta.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nExperiment finished. Plot saved to {out_path}")

if __name__ == "__main__":
    main()
