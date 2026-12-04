#!/usr/bin/env bash
set -euo pipefail

# Run CARVE on AMOS-MM Report Generation (single GPU example)
# Usage: bash scripts/run_carve.bash

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

ENV_FILE="${ENV_FILE:-${ROOT_DIR}/examples/env/my.env}"
if [[ -f "${ENV_FILE}" ]]; then
  source "${ENV_FILE}"
fi

GPUS="${GPUS:-0}" \
GPU_MODE="${GPU_MODE:-model_parallel}" \
BENCHMARK_KEY=amosmm_report \
BENCHMARK_KEYS=amosmm_report \
MODEL_KEY=hulumed-7b \
MODEL_KEYS=hulumed-7b \
MODEL_PATH="${CARVE_HULUMED_7B_MODEL_PATH}" \
METHODS="${METHODS:-carve}" \
MANIFEST_JSON="${CARVE_AMOSMM_REPORT_MANIFEST:?Set CARVE_AMOSMM_REPORT_MANIFEST to an AMOS-MM Report manifest JSON built from the official dataset}" \
IMAGE_ROOT="${CARVE_AMOSMM_IMAGE_ROOT}" \
MAX_FRAMES=32 \
MEASURE_LATENCY=1 \
MEASURE_MEMORY=1 \
MEASURE_FLOPS=0 \
bash "${ROOT_DIR}/scripts/run_hulumed.bash"
