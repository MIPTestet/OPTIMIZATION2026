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
    config_path = "experiments/models_comparison/config.yaml"
    cfg = load_config(config_path)
    
    torch.manual_seed(cfg.runtime.seed)
    np.random.seed(cfg.runtime.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.runtime.seed)
    
    models = [
        ("torchvision", "inception_v3"),
        ("torchvision", "vgg16"),
        ("transformers", "google/vit-base-patch16-224")
    ]
    
    model_names = [m[1] for m in models]
    baseline_losses = []
    hybrid_losses = []
    baseline_srs = []
    hybrid_srs = []

    print(f"Running Experiment 3: BB Models comparison over {model_names}")
    
    for backend, model_name in tqdm(models, desc="Experiment Progress", unit="model"):
        # Baseline
        cmd_base = [
            "python3", "-m", "black_box.baseline.main",
            "--config", config_path,
            "--set", f"target_model.backend={backend}",
            "--set", f"target_model.name={model_name}"
        ]
        subprocess.run(cmd_base, capture_output=True, check=True)
        res_base = torch.load(baseline_output(cfg), map_location="cpu", weights_only=False)
        baseline_losses.append(float(res_base["loss_per_iter"].nanmean(dim=0).cpu().numpy()[-1]))
        baseline_srs.append(float(res_base["success_mask"].float().mean().item()) * 100)

        # Hybrid
        cmd_hyb = [
            "python3", "-m", "black_box.hybrid.main",
            "--config", config_path,
            "--set", f"target_model.backend={backend}",
            "--set", f"target_model.name={model_name}"
        ]
        subprocess.run(cmd_hyb, capture_output=True, check=True)
        res_hyb = torch.load(hybrid_output(cfg), map_location="cpu", weights_only=False)
        hybrid_losses.append(float(res_hyb["loss_per_iter"].nanmean(dim=0).cpu().numpy()[-1]))
        hybrid_srs.append(float(res_hyb["success_mask"].float().mean().item()) * 100)

    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    x = np.arange(len(model_names))
    width = 0.35

    # Loss Plot
    ax1.bar(x - width/2, baseline_losses, width, label='Baseline', color='tab:blue')
    ax1.bar(x + width/2, hybrid_losses, width, label='Hybrid', color='tab:orange')
    ax1.set_ylabel('BB Final Loss')
    ax1.set_title('Final Loss Comparison')
    ax1.set_xticks(x)
    ax1.set_xticklabels([m.split('/')[-1] for m in model_names], rotation=15)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')

    # Success Rate Plot
    ax2.bar(x - width/2, baseline_srs, width, label='Baseline', color='tab:blue')
    ax2.bar(x + width/2, hybrid_srs, width, label='Hybrid', color='tab:orange')
    ax2.set_ylabel('Success Rate (%)')
    ax2.set_title('Success Rate Comparison')
    ax2.set_xticks(x)
    ax2.set_xticklabels([m.split('/')[-1] for m in model_names], rotation=15)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    fig.tight_layout()
    out_path = Path("experiments/models_comparison/models_comparison.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nExperiment finished. Plot saved to {out_path}")

if __name__ == "__main__":
    main()
