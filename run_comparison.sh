#!/usr/bin/env bash
# run_comparison.sh — end-to-end Black-Box vs Hybrid pipeline comparison.
#
# Steps:
#   1. Download & unpack Imagenette (if missing).
#   2. Run the pure FW Black-Box baseline.
#   3. Run the Hybrid pipeline (surrogate WB -> target BB).
#   4. Render all comparison plots + summary.
#
# All attack/model/path knobs live in a YAML config (see configs/*.yaml).
#
# Presets (map to configs/<preset>.yaml):
#   ./run_comparison.sh smoke             -> configs/smoke.yaml
#   ./run_comparison.sh full              -> configs/full_untargeted.yaml
#   ./run_comparison.sh full-targeted     -> configs/full_targeted.yaml
#   ./run_comparison.sh configs/any.yaml  -> pass a custom YAML path directly
#
# Environment variables:
#   PYTHON=python3         -> override python binary
#
# One-off overrides can be threaded through SET_ARGS, e.g.:
#   SET_ARGS='--set runtime.num_samples=10 --set attack.att_iter=500' \
#       ./run_comparison.sh smoke

set -euo pipefail

PRESET="${1:-full}"
PYTHON="${PYTHON:-python3}"
SET_ARGS="${SET_ARGS:-}"

DATA_URL="https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz"
DATA_ARCHIVE="imagenette2-320.tgz"
DATA_DIR="imagenette2-320/val"

case "${PRESET}" in
    smoke)          CONFIG="configs/smoke.yaml" ;;
    full)           CONFIG="configs/full_untargeted.yaml" ;;
    full-targeted)  CONFIG="configs/full_targeted.yaml" ;;
    *.yaml|*.yml)   CONFIG="${PRESET}" ;;
    *)
        echo "Unknown preset: ${PRESET}" >&2
        echo "Usage: $0 {smoke|full|full-targeted|<path/to/config.yaml>}" >&2
        exit 2
        ;;
esac

if [ ! -f "${CONFIG}" ]; then
    echo "Config not found: ${CONFIG}" >&2
    exit 2
fi

echo "=== [1/4] Dataset (Imagenette) ==="
if [ ! -d "${DATA_DIR}" ]; then
    if [ ! -f "${DATA_ARCHIVE}" ]; then
        echo "Downloading ${DATA_URL} ..."
        curl -L -o "${DATA_ARCHIVE}" "${DATA_URL}"
    fi
    echo "Extracting ${DATA_ARCHIVE} ..."
    tar -xzf "${DATA_ARCHIVE}"
fi

echo ""
echo "=== [2/4] Baseline (pure FW Black-Box) ==="
"${PYTHON}" -m black_box.baseline.main --config "${CONFIG}" ${SET_ARGS}

echo ""
echo "=== [3/4] Hybrid (WB surrogate -> BB target) ==="
"${PYTHON}" -m black_box.hybrid.main --config "${CONFIG}" ${SET_ARGS}

echo ""
echo "=== [4/4] Evaluation & plots ==="
"${PYTHON}" -m black_box.eval.plot --config "${CONFIG}" ${SET_ARGS}

echo ""
echo "Done. Config: ${CONFIG}"
echo "See the results_dir from the config for .pt files, plots/ and summary.txt."
