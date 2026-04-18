#!/usr/bin/env bash
# run_comparison.sh — end-to-end Black-Box vs Hybrid pipeline comparison.
#
# Steps:
#   1. Download & unpack Imagenette (if missing).
#   2. Run the pure FW Black-Box baseline.
#   3. Run the Hybrid pipeline (ResNet50 WB surrogate -> Inception v3 BB target).
#   4. Render all comparison plots + summary.
#
# Presets:
#   ./run_comparison.sh smoke       -> 5 samples, 200 iters   (quick sanity check)
#   ./run_comparison.sh full        -> 50 samples, 1000 iters (H200/A100 friendly; default)
#   ./run_comparison.sh full-targeted  -> same but --targeted 1
#
# Environment variables:
#   PYTHON=python3                  -> override python binary
#   OUT_DIR=runs/<preset>           -> override output directory

set -euo pipefail

PRESET="${1:-full}"
PYTHON="${PYTHON:-python3}"

DATA_URL="https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
DATA_ARCHIVE="imagenette2-320.tgz"
DATA_DIR="imagenette2-320/val"

case "${PRESET}" in
    smoke)
        NUM_SAMPLES=5
        BB_ITER=200
        WB_ITER=10
        TARGETED=0
        OUT_DIR="${OUT_DIR:-runs/smoke}"
        ;;
    full)
        NUM_SAMPLES=50
        BB_ITER=1000
        WB_ITER=20
        TARGETED=0
        OUT_DIR="${OUT_DIR:-runs/full_untargeted}"
        ;;
    full-targeted)
        NUM_SAMPLES=50
        BB_ITER=1000
        WB_ITER=20
        TARGETED=1
        OUT_DIR="${OUT_DIR:-runs/full_targeted}"
        ;;
    *)
        echo "Unknown preset: ${PRESET}" >&2
        echo "Usage: $0 {smoke|full|full-targeted}" >&2
        exit 2
        ;;
esac

mkdir -p "${OUT_DIR}"

echo "=== [1/4] Dataset (Imagenette) ==="
if [ ! -d "${DATA_DIR}" ]; then
    if [ ! -f "${DATA_ARCHIVE}" ]; then
        echo "Downloading ${DATA_URL} ..."
        curl -L -o "${DATA_ARCHIVE}" "${DATA_URL}"
    fi
    echo "Extracting ${DATA_ARCHIVE} ..."
    tar -xzf "${DATA_ARCHIVE}"
fi

COMMON_ARGS=(
    --data_dir "${DATA_DIR}"
    --num_samples "${NUM_SAMPLES}"
    --att_iter "${BB_ITER}"
    --eps 0.05
    --att_lr 0.01
    --grad_est_batch_size 25
    --delta 0.01
    --q_limit 50000
    --beta1 0.99
    --sensing_type gaussian
    --order inf
    --targeted "${TARGETED}"
    --log_every 50
    --bb_model inception_v3
)

BASELINE_PT="${OUT_DIR}/baseline.pt"
HYBRID_PT="${OUT_DIR}/hybrid.pt"
PLOTS_DIR="${OUT_DIR}/plots"

echo ""
echo "=== [2/4] Baseline (pure FW Black-Box) ==="
"${PYTHON}" -m black_box.baseline.main "${COMMON_ARGS[@]}" --output "${BASELINE_PT}"

echo ""
echo "=== [3/4] Hybrid (WB surrogate -> BB target) ==="
"${PYTHON}" -m black_box.hybrid.main "${COMMON_ARGS[@]}" \
    --wb_model resnet50 \
    --wb_iter "${WB_ITER}" \
    --wb_lr 0.1 \
    --wb_beta1 0.99 \
    --extra_noise 0 \
    --output "${HYBRID_PT}"

echo ""
echo "=== [4/4] Evaluation & plots ==="
"${PYTHON}" -m black_box.eval.plot \
    --baseline "${BASELINE_PT}" \
    --hybrid "${HYBRID_PT}" \
    --out "${PLOTS_DIR}"

echo ""
echo "Done. See ${PLOTS_DIR}/ for success/loss curves, summary.txt and examples."
