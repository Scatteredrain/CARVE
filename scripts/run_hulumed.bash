#!/usr/bin/env bash
set -euo pipefail

# --- NFS-safe self re-exec: run from a stable /tmp copy so that editing this
#     file mid-run, or an NFS file handle going stale during a long run, cannot
#     make bash's incremental script reads fail with "Stale file handle".
#     Uses distinct var names so it does not clash with a parent launcher's guard. ---
if [[ -z "${_E3D_MAIN_REEXEC:-}" ]]; then
  export _E3D_MAIN_REEXEC=1
  export _E3D_MAIN_ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  _e3d_main_stable="$(mktemp "${TMPDIR:-/tmp}/$(basename "${BASH_SOURCE[0]}").XXXXXX")"
  cat "${BASH_SOURCE[0]}" >"${_e3d_main_stable}"
  export _E3D_MAIN_STABLE="${_e3d_main_stable}"
  exec bash "${_e3d_main_stable}" "$@"
fi
[[ -n "${_E3D_MAIN_STABLE:-}" ]] && trap 'rm -f "${_E3D_MAIN_STABLE}"' EXIT

ROOT_DIR="${_E3D_MAIN_ROOT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DEFAULTS_CONFIG="${DEFAULTS_CONFIG:-${ROOT_DIR}/configs/launcher_defaults.json}"
OUTPUT_LAYOUT="${OUTPUT_LAYOUT:-auto}"

PYTHON_BIN="${PYTHON_BIN:-python}"
GPUS="${GPUS:-0}"
GPU_MODE="${GPU_MODE:-model_parallel}"

BENCHMARK_KEY="${BENCHMARK_KEY:-amosmm_report}"
BENCHMARK_KEYS="${BENCHMARK_KEYS:-${BENCHMARK_KEY}}"
MODEL_KEY="${MODEL_KEY:-hulumed-7b}"
MODEL_KEYS="${MODEL_KEYS:-${MODEL_KEY}}"
METHODS="${METHODS:-carve}"

LIMIT="${LIMIT:-0}"
SPLIT="${SPLIT:-val}"
SEED="${SEED:-42}"
BATCH_SIZE="${BATCH_SIZE:-}"
PROCESSOR_MAX_TOKENS="${PROCESSOR_MAX_TOKENS:-}"
MAX_FRAMES="${MAX_FRAMES:-}"
MAX_RESOLUTION="${MAX_RESOLUTION:-}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-}"

TEMPERATURE="${TEMPERATURE:-}"
TOP_P="${TOP_P:-}"
REPETITION_PENALTY="${REPETITION_PENALTY:-}"
TRANSFER_MODE="${TRANSFER_MODE:-}"

MEASURE_LATENCY="${MEASURE_LATENCY:-}"
MEASURE_MEMORY="${MEASURE_MEMORY:-}"
MEASURE_FLOPS="${MEASURE_FLOPS:-}"
SAVE_VISUALIZATIONS="${SAVE_VISUALIZATIONS:-}"
VIS_MAX_SLICES="${VIS_MAX_SLICES:-}"
VIS_SAMPLE_LIMIT="${VIS_SAMPLE_LIMIT:-}"

display_or_auto() {
  local value="$1"
  if [[ -n "${value}" ]]; then
    printf '%s\n' "${value}"
  else
    printf '%s\n' "<auto-from-config>"
  fi
}

resolve_launcher_default() {
  local benchmark_key="$1"
  local model_key="$2"
  local field_name="$3"
  if [[ ! -f "${DEFAULTS_CONFIG}" ]]; then
    return 0
  fi
  "${PYTHON_BIN}" - "${DEFAULTS_CONFIG}" "${benchmark_key}" "${model_key}" "${field_name}" <<'PY'
from __future__ import annotations
import json
import sys
from pathlib import Path

config_path = Path(sys.argv[1])
benchmark_key = sys.argv[2]
model_key = sys.argv[3]
field_name = sys.argv[4]
payload = json.loads(config_path.read_text(encoding="utf-8"))

value = None
for container in (
    payload.get("benchmark_model", {}).get(f"{benchmark_key}::{model_key}", {}),
    payload.get("model", {}).get(model_key, {}),
    payload.get("benchmark", {}).get(benchmark_key, {}),
    payload.get("global", {}),
):
    if isinstance(container, dict) and field_name in container:
        value = container[field_name]
        break

if value is None:
    raise SystemExit(0)
if isinstance(value, bool):
    print("1" if value else "0")
else:
    print(value)
PY
}

resolve_effective_value() {
  local explicit_value="$1"
  local benchmark_key="$2"
  local model_key="$3"
  local field_name="$4"
  if [[ -n "${explicit_value}" ]]; then
    printf '%s\n' "${explicit_value}"
    return 0
  fi
  resolve_launcher_default "${benchmark_key}" "${model_key}" "${field_name}"
}

PRIMARY_BENCHMARK_KEY="$(echo "${BENCHMARK_KEY}" | xargs)"
PRIMARY_MODEL_KEY="$(echo "${MODEL_KEY}" | xargs)"
DISPLAY_BATCH_SIZE="$(resolve_effective_value "${BATCH_SIZE}" "${PRIMARY_BENCHMARK_KEY}" "${PRIMARY_MODEL_KEY}" "batch_size")"
DISPLAY_PROCESSOR_MAX_TOKENS="$(resolve_effective_value "${PROCESSOR_MAX_TOKENS}" "${PRIMARY_BENCHMARK_KEY}" "${PRIMARY_MODEL_KEY}" "processor_max_tokens")"
DISPLAY_MAX_FRAMES="$(resolve_effective_value "${MAX_FRAMES}" "${PRIMARY_BENCHMARK_KEY}" "${PRIMARY_MODEL_KEY}" "max_frames")"
DISPLAY_MAX_RESOLUTION="$(resolve_effective_value "${MAX_RESOLUTION}" "${PRIMARY_BENCHMARK_KEY}" "${PRIMARY_MODEL_KEY}" "max_resolution")"
DISPLAY_MAX_NEW_TOKENS="$(resolve_effective_value "${MAX_NEW_TOKENS}" "${PRIMARY_BENCHMARK_KEY}" "${PRIMARY_MODEL_KEY}" "max_new_tokens")"
DISPLAY_TEMPERATURE="$(resolve_effective_value "${TEMPERATURE}" "${PRIMARY_BENCHMARK_KEY}" "${PRIMARY_MODEL_KEY}" "temperature")"
DISPLAY_TOP_P="$(resolve_effective_value "${TOP_P}" "${PRIMARY_BENCHMARK_KEY}" "${PRIMARY_MODEL_KEY}" "top_p")"
DISPLAY_REPETITION_PENALTY="$(resolve_effective_value "${REPETITION_PENALTY}" "${PRIMARY_BENCHMARK_KEY}" "${PRIMARY_MODEL_KEY}" "repetition_penalty")"
DISPLAY_MEASURE_LATENCY="$(resolve_effective_value "${MEASURE_LATENCY}" "${PRIMARY_BENCHMARK_KEY}" "${PRIMARY_MODEL_KEY}" "measure_latency")"
DISPLAY_MEASURE_MEMORY="$(resolve_effective_value "${MEASURE_MEMORY}" "${PRIMARY_BENCHMARK_KEY}" "${PRIMARY_MODEL_KEY}" "measure_memory")"
DISPLAY_MEASURE_FLOPS="$(resolve_effective_value "${MEASURE_FLOPS}" "${PRIMARY_BENCHMARK_KEY}" "${PRIMARY_MODEL_KEY}" "measure_flops")"
DISPLAY_SAVE_VISUALIZATIONS="$(resolve_effective_value "${SAVE_VISUALIZATIONS}" "${PRIMARY_BENCHMARK_KEY}" "${PRIMARY_MODEL_KEY}" "save_visualizations")"

DATE_TAG="$(date +%m%d)"
RUN_NAME_DEFAULT="${DATE_TAG}_${BENCHMARK_KEY}_${MODEL_KEY}"
RUN_NAME="${RUN_NAME:-${RUN_NAME_DEFAULT}}"
OUT_ROOT="${OUT_ROOT:-${ROOT_DIR}/runs_main/${RUN_NAME}}"

echo "=========================================="
echo "CARVE benchmark runner"
echo "gpus:                 ${GPUS}"
echo "gpu_mode:             ${GPU_MODE}"
echo "output_layout:        ${OUTPUT_LAYOUT}"
echo "defaults_config:      ${DEFAULTS_CONFIG}"
echo "benchmark_keys:       ${BENCHMARK_KEYS}"
echo "model_keys:           ${MODEL_KEYS}"
echo "methods:              ${METHODS}"
echo "limit:                ${LIMIT}"
echo "split:                ${SPLIT}"
echo "seed:                 ${SEED}"
echo "batch_size:           ${DISPLAY_BATCH_SIZE}"
echo "processor_max_tokens: ${DISPLAY_PROCESSOR_MAX_TOKENS}"
echo "max_frames:           ${DISPLAY_MAX_FRAMES}"
echo "max_resolution:       ${DISPLAY_MAX_RESOLUTION}"
echo "max_new_tokens:       ${DISPLAY_MAX_NEW_TOKENS}"
echo "temperature:          ${DISPLAY_TEMPERATURE}"
echo "top_p:                ${DISPLAY_TOP_P}"
echo "repetition_penalty:   ${DISPLAY_REPETITION_PENALTY}"
echo "measure_latency:      ${DISPLAY_MEASURE_LATENCY}"
echo "measure_memory:       ${DISPLAY_MEASURE_MEMORY}"
echo "measure_flops:        ${DISPLAY_MEASURE_FLOPS}"
echo "save_visualizations:  ${DISPLAY_SAVE_VISUALIZATIONS}"
echo "out_root:             ${OUT_ROOT}"
echo "=========================================="

run_model_parallel() {
  CUDA_VISIBLE_DEVICES="${GPUS}" \
  PYTHON_BIN="${PYTHON_BIN}" \
  BENCHMARK_KEYS="${BENCHMARK_KEYS}" \
  MODEL_KEYS="${MODEL_KEYS}" \
  METHODS="${METHODS}" \
  LIMIT="${LIMIT}" \
  SPLIT="${SPLIT}" \
  SEED="${SEED}" \
  BATCH_SIZE="${BATCH_SIZE}" \
  PROCESSOR_MAX_TOKENS="${PROCESSOR_MAX_TOKENS}" \
  MAX_FRAMES="${MAX_FRAMES}" \
  MAX_RESOLUTION="${MAX_RESOLUTION}" \
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" \
  TEMPERATURE="${TEMPERATURE}" \
  TOP_P="${TOP_P}" \
  REPETITION_PENALTY="${REPETITION_PENALTY}" \
  TRANSFER_MODE="${TRANSFER_MODE}" \
  MEASURE_LATENCY="${MEASURE_LATENCY}" \
  MEASURE_MEMORY="${MEASURE_MEMORY}" \
  MEASURE_FLOPS="${MEASURE_FLOPS}" \
  SAVE_VISUALIZATIONS="${SAVE_VISUALIZATIONS}" \
  VIS_MAX_SLICES="${VIS_MAX_SLICES}" \
  VIS_SAMPLE_LIMIT="${VIS_SAMPLE_LIMIT}" \
  OUT_ROOT="${OUT_ROOT}" \
  OUTPUT_LAYOUT="${OUTPUT_LAYOUT}" \
  MANIFEST_JSON="${MANIFEST_JSON:-}" \
  IMAGE_ROOT="${IMAGE_ROOT:-}" \
  MODEL_PATH="${MODEL_PATH:-}" \
  CONFIG_PATH="${CONFIG_PATH:-}" \
  DEFAULTS_CONFIG="${DEFAULTS_CONFIG}" \
  EXTRA_ARGS="${EXTRA_ARGS:-}" \
  bash "${ROOT_DIR}/scripts/run_benchmark.bash"
}

case "${GPU_MODE}" in
  model_parallel)
    run_model_parallel
    ;;
  *)
    echo "Unsupported GPU_MODE=${GPU_MODE}. Use model_parallel."
    exit 1
    ;;
esac
