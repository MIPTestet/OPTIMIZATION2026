# OPTIMIZATION2026 — Black-Box branch

Pipeline for evaluating the hypothesis:

> A White-Box Frank-Wolfe attack on a **surrogate** model produces a perturbation
> `δ_wb` that, thanks to transferability, already pushes the image near the
> decision boundary of a **different target** model. Starting the Black-Box
> Frank-Wolfe attack from `x_ori + δ_wb` should reach a successful adversarial
> example in fewer target-model queries than starting from `x_ori` alone.

This branch contains:

1. **`FrankWolfeBlackBoxAttack`** ([black_box/common/fw_black.py](black_box/common/fw_black.py)) —
   a PyTorch port of the zeroth-order Frank-Wolfe attack from the AAAI'20 paper
   *"A Frank-Wolfe Framework for Efficient and Effective Adversarial Attacks"*
   (Chen et al., arXiv:1811.10828), with antithetic Gaussian gradient estimation,
   momentum and adaptive-lr decay. Supports **warm-start** from a pre-perturbed
   image (required for Hybrid).
2. Two end-to-end pipelines:
   - **Baseline** ([black_box/baseline/main.py](black_box/baseline/main.py))
     `Imagenette → FW Black-Box (cold-start) → adversarial`
   - **Hybrid** ([black_box/hybrid/main.py](black_box/hybrid/main.py))
     `Imagenette → FW White-Box on surrogate → x_wb → FW Black-Box on target → adversarial`
3. Evaluation & plots ([black_box/eval/plot.py](black_box/eval/plot.py)) — all
   visualisation happens post-hoc from the saved `.pt` files, so no CPU is
   wasted rendering during the attack.

## Quick start

```bash
pip install -r requirements.txt
./run_comparison.sh smoke          # 5 samples, ~1 min on GPU
# or, on a real GPU (H200 / A100):
./run_comparison.sh full           # 50 samples untargeted
./run_comparison.sh full-targeted  # 50 samples targeted
```

The script downloads Imagenette on first run, then executes (with the chosen
config):

1. `python -m black_box.baseline.main --config <yaml>` → `<results_dir>/baseline.pt`
2. `python -m black_box.hybrid.main   --config <yaml>` → `<results_dir>/hybrid.pt`
3. `python -m black_box.eval.plot     --config <yaml>` → `<results_dir>/plots/*.png`

You can also pass a custom config path directly:
`./run_comparison.sh configs/hf_vit.yaml`.

## Configuration

All knobs live in a single YAML per experiment (see [configs/](configs/)). The
three scripts (`baseline`, `hybrid`, `eval`) read the same config, so results
land in a consistent directory and you can't accidentally pair a baseline `.pt`
with a mismatched hybrid `.pt`.

Example ([configs/full_untargeted.yaml](configs/full_untargeted.yaml)):

```yaml
paths:
  data_dir: imagenette2-320/val
  results_dir: runs/full_untargeted

runtime:
  num_samples: 50
  seed: 42
  log_every: 50

attack:
  eps: 0.05
  order: inf          # 'inf' or '2'
  targeted: false
  att_iter: 1000
  att_lr: 0.01
  grad_est_batch_size: 25
  delta: 0.01
  q_limit: 50000
  beta1: 0.99
  sensing_type: gaussian

white_box:            # used by hybrid/main.py only
  iter: 20
  lr: 0.1
  beta1: 0.99
  batch: 8

hybrid:
  extra_noise: false  # true => add U(-eps, eps) noise after WB

target_model:
  backend: torchvision
  name: inception_v3

surrogate_model:
  backend: torchvision
  name: resnet50
```

### Config sections

| Section | Purpose |
|---|---|
| `paths` | `data_dir`, `results_dir`, `plots_dir` (defaults to `results_dir/plots`), `baseline_pt`, `hybrid_pt` filenames |
| `runtime` | `cuda_visible_devices`, `seed`, `num_samples`, `log_every`, `quiet` |
| `attack` | Black-Box FW: `eps`, `order`, `targeted`, `att_iter`, `att_lr`, `grad_est_batch_size`, `delta`, `q_limit`, `beta1`, `sensing_type` |
| `white_box` | Surrogate WB (hybrid only): `eps` (defaults to `attack.eps`), `iter`, `lr`, `beta1`, `batch` |
| `hybrid` | `extra_noise` (uniform exploration noise after WB, off by default) |
| `target_model` | Target model for BB: `backend`, `name`, optional `image_size`, `trust_remote_code` |
| `surrogate_model` | Surrogate for WB stage (hybrid only): same fields as `target_model` |

### Model backends

Both `target_model` and `surrogate_model` accept two backends:

- **`torchvision`** — names: `resnet50`, `inception_v3` (default ImageNet-1K weights,
  native image sizes 224 / 299).
- **`transformers`** — any `AutoModelForImageClassification` model id from the
  HuggingFace Hub. The image processor contributes the mean/std/image_size
  automatically. Requires `pip install transformers`.

HuggingFace example ([configs/hf_vit.yaml](configs/hf_vit.yaml)):

```yaml
target_model:
  backend: transformers
  name: google/vit-base-patch16-224
surrogate_model:
  backend: torchvision
  name: resnet50
```

### One-off overrides

Instead of editing YAML, use repeated `--set KEY=VALUE` flags with dotted keys:

```bash
python -m black_box.baseline.main --config configs/smoke.yaml \
    --set runtime.num_samples=10 \
    --set attack.att_iter=500 \
    --set paths.results_dir=runs/my_test
```

`--print-config` dumps the resolved config (after YAML + overrides) and exits —
handy for verifying what a run will actually use:

```bash
python -m black_box.baseline.main --config configs/smoke.yaml --print-config
```

### CUDA device selection

Set `runtime.cuda_visible_devices` in the YAML (or via `--set`) to pin the run
to a specific GPU. The loader applies `CUDA_VISIBLE_DEVICES` before any CUDA
call, so `pick_device()` observes the right set:

```yaml
runtime:
  cuda_visible_devices: "0,1"
```

## Outputs

Each run writes into `paths.results_dir`:

- `baseline.pt` / `hybrid.pt` — PyTorch dict with per-sample adversarial
  tensors, `success_per_iter` / `loss_per_iter` / `query_per_iter` curves
  `[N, T]`, the warm-start tensor, attack config and summary stats.
- `baseline.pt.log.jsonl` / `hybrid.pt.log.jsonl` — one JSON line per sample
  (id, labels, success, stop_iter, stop_query, final_loss, L_inf, L_2,
  wall-time) + a final `summary` line.
- `baseline.config.yaml` / `hybrid.config.yaml` — resolved config snapshot for
  reproducibility.

`black_box/eval/plot.py` then produces, in `plots_dir`:

- `success_vs_iter.png` — cumulative success rate vs iteration (**required**)
- `loss_vs_iter.png` — mean attack loss vs iteration (**required**)
- `success_vs_queries.png` — success rate as a function of model queries
- `distortion_hist.png` — histogram of `L_inf` / `L_2` distortion for
  successful attacks
- `examples_baseline.png` / `examples_hybrid.png` — sample grids
  (`original | (x_wb) | adversarial | |δ|·10`)
- `summary.txt` / `summary.json` — side-by-side metrics table

Legends in the plots match the task spec exactly:
`"Pure FW Black-Box"` vs `"White-Box + Noise + FW Black-Box"`.

## Repository layout

```
OPTIMIZATION2026/
├── data.py                         # Imagenette loader (shared with white-box branch)
├── fw_attack.py                    # 1:1 PyTorch port of FW.py (surrogate WB)
├── main.py                         # white-box-only CLI (preserved from white-box branch)
├── run_comparison.sh               # end-to-end baseline vs hybrid driver
├── requirements.txt
├── configs/
│   ├── smoke.yaml
│   ├── full_untargeted.yaml
│   ├── full_targeted.yaml
│   └── hf_vit.yaml                 # HuggingFace backend example
└── black_box/
    ├── common/
    │   ├── config.py               # Config dataclasses + YAML loader + --set overrides
    │   ├── cli.py                  # --config / --set / --print-config argparse
    │   ├── fw_white.py             # copy of fw_attack.py imported by hybrid
    │   ├── fw_black.py             # FrankWolfeBlackBoxAttack (warm-start capable)
    │   ├── models.py               # NormalizedModel + torchvision / transformers dispatch
    │   ├── pipeline.py             # label remap, correctness filtering, target generation
    │   ├── metrics.py              # IterationTracker (per-iter loss/success/query)
    │   └── runner.py               # shared BB evaluation loop + JSONL logging
    ├── baseline/main.py            # Baseline pipeline entrypoint
    ├── hybrid/main.py              # Hybrid pipeline entrypoint
    └── eval/plot.py                # post-hoc plotting & summary
```

## Algorithm notes

**BB gradient estimator** (antithetic Gaussian):
`q = (1/b) Σᵢ [f(x + δ uᵢ) − f(x − δ uᵢ)] / (2δ) · uᵢ` with `uᵢ ~ N(0, I)`.
Cost: `2·b` queries per iteration.

**BB FW step**:
```
m_t  ← β m_{t-1} + (1-β) q_t
ŝ_t  ← grad_normalization(m_t, ‖·‖)
v_t  ← sign · (-ε) · ŝ_t  +  x_ori      ( sign = +1 targeted, −1 untargeted )
d_t  ← v_t − x_t
x_{t+1} = clip(x_t + lr_t · d_t, 0, 1)
```
`lr_t` decays as `lr / sqrt(iter − start_decay + 1)` once the loss plateaus
(`hist_len = 5` last loss values no longer improving).

**Hybrid warm start**: `x_start = clip_ε(x_ori + δ_wb)` where `δ_wb` is the
output of the surrogate White-Box FW attack. Because we always project
`x − x_ori` back into the `ε`-ball before the BB step, a larger surrogate `ε`
could be used for exploration without breaking the final distortion budget.

## Interpreting results

Look at `summary.txt` for the bottom line. Then cross-check with the plots:
- **Hybrid wins if** `success_vs_iter` (and `success_vs_queries`) of the hybrid
  curve sits above the baseline curve, and `mean_iter_success` /
  `mean_query_success` are lower for hybrid.
- If not, it's usually because the surrogate and target transfer poorly at
  this `ε`: `wb_success_rate` in hybrid's meta will be high but the BB-side
  success at `t=0` (from `loss_per_iter` / `success_per_iter`) will be close
  to zero. Increase `white_box.iter` or raise `white_box.eps` slightly.
