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
     `Imagenette → FW White-Box on ResNet50 (surrogate) → x_wb → FW Black-Box on Inception v3 (target) → adversarial`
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

The script downloads Imagenette on first run, then executes:
1. `python -m black_box.baseline.main ...` → `runs/<preset>/baseline.pt`
2. `python -m black_box.hybrid.main   ...` → `runs/<preset>/hybrid.pt`
3. `python -m black_box.eval.plot     ...` → `runs/<preset>/plots/*.png`

## Manual invocation

```bash
python -m black_box.baseline.main \
    --data_dir imagenette2-320/val \
    --num_samples 50 \
    --att_iter 1000 \
    --eps 0.05 \
    --output baseline.pt

python -m black_box.hybrid.main \
    --data_dir imagenette2-320/val \
    --num_samples 50 \
    --att_iter 1000 \
    --wb_iter 20 \
    --eps 0.05 \
    --output hybrid.pt

python -m black_box.eval.plot \
    --baseline baseline.pt --hybrid hybrid.pt --out plots/
```

### Important flags

| Flag | Default | Meaning |
|------|---------|---------|
| `--bb_model` | `inception_v3` | Target model for the Black-Box attack |
| `--wb_model` *(hybrid only)* | `resnet50` | Surrogate model for the White-Box stage |
| `--targeted 0/1` | `0` | 0 = untargeted, 1 = targeted (random class) |
| `--order inf/2` | `inf` | Perturbation norm |
| `--eps` | `0.05` | Perturbation budget |
| `--att_iter` | `1000` | Max BB iterations per sample |
| `--grad_est_batch_size` | `25` | # antithetic Gaussian samples (→ `2*b` queries/iter) |
| `--delta` | `0.01` | Finite-difference step size |
| `--q_limit` | `50000` | Per-sample query budget |
| `--log_every` | `50` | BB-iteration logging cadence |
| `--extra_noise 0/1` *(hybrid)* | `0` | Add uniform `U(-eps, eps)` noise after WB |
| `--quiet` | off | Suppress per-iteration logs (tqdm + summary still shown) |

## Outputs

Each run writes:
- `<output>.pt` — PyTorch dict with per-sample adversarial tensors,
  `success_per_iter` / `loss_per_iter` / `query_per_iter` curves `[N, T]`, the
  warm-start tensor, attack config and summary stats.
- `<output>.pt.log.jsonl` — one JSON line per sample (id, labels, success,
  stop_iter, stop_query, final_loss, L_inf, L_2, wall-time) + a final
  `summary` line.

`black_box/eval/plot.py` consumes two `.pt` files and produces, in `--out`:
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
└── black_box/
    ├── common/
    │   ├── fw_white.py             # copy of fw_attack.py imported by hybrid
    │   ├── fw_black.py             # FrankWolfeBlackBoxAttack (warm-start capable)
    │   ├── models.py               # NormalizedModel + build_model('resnet50'|'inception_v3')
    │   ├── pipeline.py             # label remap, correctness filtering, target generation
    │   ├── metrics.py              # IterationTracker (per-iter loss/success/query)
    │   ├── runner.py               # shared BB evaluation loop + JSONL logging
    │   └── cli.py                  # common argparse + logging setup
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
- If not, it's usually because the surrogate (ResNet50) and target (Inception
  v3) transfer poorly at this `ε`: `wb_success_rate` in hybrid's meta will be
  high but the BB-side success at `t=0` (from `loss_per_iter` /
  `success_per_iter`) will be close to zero. Increase `--wb_iter` or raise
  `--wb_eps` slightly.
