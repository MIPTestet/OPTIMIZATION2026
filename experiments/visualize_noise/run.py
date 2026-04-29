import os
import sys
import torch
import numpy as np
import subprocess
from pathlib import Path
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from black_box.common.config import load_config, hybrid_output

def _to_img(t: torch.Tensor) -> np.ndarray:
    """CHW float [0,1] tensor -> HWC float numpy for imshow."""
    return t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()

def main():
    config_path = "experiments/visualize_noise/config.yaml"
    cfg = load_config(config_path)
    
    torch.manual_seed(cfg.runtime.seed)
    np.random.seed(cfg.runtime.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.runtime.seed)

    print(f"Running Experiment 4: Visualize Noise on 4 samples")
    
    cmd = [
        "python3", "-m", "black_box.hybrid.main",
        "--config", config_path,
        "--set", "runtime.num_samples=4" # Ensure we run exactly 4 images
    ]
    subprocess.run(cmd, capture_output=True, check=True)
    res_path = hybrid_output(cfg)
        
    res = torch.load(res_path, map_location="cpu", weights_only=False)
    
    orig_images = res["orig_images"]
    adv_images = res["adv_images"]
    
    num_pairs = min(4, len(orig_images))

    fig, axes = plt.subplots(num_pairs, 2, figsize=(6, 3 * num_pairs))
    
    if num_pairs == 1:
        axes = np.array([axes])
        
    for i in range(num_pairs):
        axes[i, 0].imshow(_to_img(orig_images[i]))
        axes[i, 0].axis("off")
        if i == 0:
            axes[i, 0].set_title("Original Image")
            
        axes[i, 1].imshow(_to_img(adv_images[i]))
        axes[i, 1].axis("off")
        if i == 0:
            axes[i, 1].set_title("Adversarial Image")

    fig.tight_layout()
    
    out_path = Path("experiments/visualize_noise/visualize_noise.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nExperiment finished. Image saved to {out_path}")

if __name__ == "__main__":
    main()
