import sys
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from black_box.common.config import load_config, hybrid_output


NOISE_SCALE = 5.0
NUM_EXAMPLES = 2


def _to_img(t: torch.Tensor) -> np.ndarray:
    """CHW float [0,1] tensor -> HWC float numpy for imshow."""
    return t.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()


def _amplify_noise(base: torch.Tensor, perturbed: torch.Tensor, scale: float) -> torch.Tensor:
    """Visualize the image with amplified perturbation: base + scale * (perturbed - base)."""
    return (base + scale * (perturbed - base)).clamp(0, 1)


def main():
    config_path = "experiments/visualize_noise/config.yaml"
    cfg = load_config(config_path)

    torch.manual_seed(cfg.runtime.seed)
    np.random.seed(cfg.runtime.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.runtime.seed)

    print("Running visualization experiment: original -> WB -> BB")

    cmd = [
        sys.executable, "-m", "black_box.hybrid.main",
        "--config", config_path,
        "--set", f"runtime.num_samples={NUM_EXAMPLES}",
    ]
    subprocess.run(cmd, check=True)
    res_path = hybrid_output(cfg)

    res = torch.load(res_path, map_location="cpu", weights_only=False)

    orig_images = res["orig_images"]
    adv_images = res["adv_images"]
    x_wb = res.get("meta", {}).get("x_wb")
    if x_wb is None:
        raise RuntimeError("x_wb was not found in hybrid.pt meta; cannot render the WB stage.")

    wb_vis = _amplify_noise(orig_images, x_wb, NOISE_SCALE)
    bb_vis = _amplify_noise(orig_images, adv_images, NOISE_SCALE)

    num_examples = min(NUM_EXAMPLES, len(orig_images), len(adv_images), len(x_wb))
    fig, axes = plt.subplots(num_examples, 3, figsize=(9, 3 * num_examples))

    if num_examples == 1:
        axes = np.array([axes])

    for i in range(num_examples):
        axes[i, 0].imshow(_to_img(orig_images[i]))
        axes[i, 0].axis("off")

        axes[i, 1].imshow(_to_img(wb_vis[i]))
        axes[i, 1].axis("off")

        axes[i, 2].imshow(_to_img(bb_vis[i]))
        axes[i, 2].axis("off")

    axes[-1, 0].text(
        0.5, -0.08, "Original",
        transform=axes[-1, 0].transAxes,
        ha="center", va="top", fontsize=18
    )

    axes[-1, 1].text(
        0.5, -0.08, "After white-box\n(noise x5)",
        transform=axes[-1, 1].transAxes,
        ha="center", va="top", fontsize=18
    )

    axes[-1, 2].text(
        0.5, -0.08, "After black-box\n(noise x5)",
        transform=axes[-1, 2].transAxes,
        ha="center", va="top", fontsize=18
    )

    fig.tight_layout(rect=[0, 0.06, 1, 1])

    out_path = Path("experiments/visualize_noise/visualize_noise.png")
    plt.savefig(out_path, dpi=150)
    print(f"\nExperiment finished. Image saved to {out_path}")


if __name__ == "__main__":
    main()
