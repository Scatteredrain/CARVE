#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}"
DEFAULTS_CONFIG="${DEFAULTS_CONFIG:-${ROOT_DIR}/configs/launcher_defaults.json}"
OUTPUT_LAYOUT="${OUTPUT_LAYOUT:-auto}"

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
EXTRA_ARGS="${EXTRA_ARGS:-}"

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

resolve_method_out() {
  local out_root="$1"
  local benchmark_key="$2"
  local model_key="$3"
  local method="$4"
  local benchmark_count="$5"
  local model_count="$6"
  local layout="${OUTPUT_LAYOUT}"
  case "${layout}" in
    flat)
      printf '%s\n' "${out_root}/${method}"
      ;;
    nested)
      printf '%s\n' "${out_root}/${benchmark_key}/${model_key}/${method}"
      ;;
    auto)
      if [[ "${benchmark_count}" -le 1 && "${model_count}" -le 1 ]]; then
        printf '%s\n' "${out_root}/${method}"
      elif [[ "${benchmark_count}" -le 1 ]]; then
        printf '%s\n' "${out_root}/${model_key}/${method}"
      elif [[ "${model_count}" -le 1 ]]; then
        printf '%s\n' "${out_root}/${benchmark_key}/${method}"
      else
        printf '%s\n' "${out_root}/${benchmark_key}/${model_key}/${method}"
      fi
      ;;
    *)
      echo "Unsupported OUTPUT_LAYOUT=${layout}. Use auto, flat, or nested." >&2
      exit 1
      ;;
  esac
}

resolve_model_path() {
  local model_key="$1"
  case "${model_key}" in
    hulumed-7b)
      printf '%s\n' "${MODEL_PATH:-${CARVE_HULUMED_7B_MODEL_PATH:-}}"
      ;;
    *)
      printf '%s\n' "${MODEL_PATH:-}"
      ;;
  esac
}

resolve_supported_methods() {
  local model_key="$1"
  cd "${ROOT_DIR}" && \
    PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}" "${PYTHON_BIN}" -c \
      "from carve.benchmarks.registry import RUNTIME_SUPPORTED_METHODS_BY_MODEL; print(','.join(RUNTIME_SUPPORTED_METHODS_BY_MODEL.get('${model_key}', ()) or ()))"
}

is_supported_combo() {
  local benchmark_key="$1"
  local model_key="$2"
  local method="$3"
  cd "${ROOT_DIR}" && \
    PYTHONPATH="${ROOT_DIR}/src:${PYTHONPATH:-}" "${PYTHON_BIN}" -c \
      "from carve.benchmarks.registry import RUNTIME_SUPPORTED_BENCHMARKS_BY_MODEL, RUNTIME_SUPPORTED_METHODS_BY_MODEL; import sys; b='${benchmark_key}' in RUNTIME_SUPPORTED_BENCHMARKS_BY_MODEL.get('${model_key}', ()); m='${method}' in RUNTIME_SUPPORTED_METHODS_BY_MODEL.get('${model_key}', ()); sys.exit(0 if (b and m) else 1)"
}

DATE_TAG="$(date +%m%d)"
RUN_TAG="${RUN_TAG:-${DATE_TAG}_unified_benchmark}"
OUT_ROOT="${OUT_ROOT:-${ROOT_DIR}/runs_smoke/${RUN_TAG}}"
mkdir -p "${OUT_ROOT}"

IFS=',' read -r -a BENCHMARK_LIST <<< "${BENCHMARK_KEYS}"
IFS=',' read -r -a MODEL_LIST <<< "${MODEL_KEYS}"
BENCHMARK_COUNT="${#BENCHMARK_LIST[@]}"
MODEL_COUNT="${#MODEL_LIST[@]}"

for benchmark_key_raw in "${BENCHMARK_LIST[@]}"; do
  benchmark_key="$(echo "${benchmark_key_raw}" | xargs)"
  [[ -z "${benchmark_key}" ]] && continue
  for model_key_raw in "${MODEL_LIST[@]}"; do
    model_key="$(echo "${model_key_raw}" | xargs)"
    [[ -z "${model_key}" ]] && continue

    model_path_resolved="$(resolve_model_path "${model_key}")"
    if [[ -z "${model_path_resolved}" ]]; then
      echo "MODEL_PATH is empty for MODEL_KEY=${model_key}."
      echo "Set MODEL_PATH directly or export the corresponding CARVE_*_MODEL_PATH env var."
      exit 1
    fi

    methods_expanded="${METHODS}"
    if [[ "${methods_expanded}" == "all" || "${methods_expanded}" == "supported" ]]; then
      methods_expanded="$(resolve_supported_methods "${model_key}")"
    fi

    IFS=',' read -r -a METHOD_LIST <<< "${methods_expanded}"
    for method in "${METHOD_LIST[@]}"; do
      method="$(echo "${method}" | xargs)"
      if [[ -z "${method}" ]]; then
        continue
      fi
      if ! is_supported_combo "${benchmark_key}" "${model_key}" "${method}"; then
        echo "Skipping unsupported combo: benchmark=${benchmark_key}, model=${model_key}, method=${method}"
        continue
      fi
      method_out="$(resolve_method_out "${OUT_ROOT}" "${benchmark_key}" "${model_key}" "${method}" "${BENCHMARK_COUNT}" "${MODEL_COUNT}")"
      mkdir -p "${method_out}"
      resolved_batch_size="$(resolve_effective_value "${BATCH_SIZE}" "${benchmark_key}" "${model_key}" "batch_size")"
      resolved_processor_max_tokens="$(resolve_effective_value "${PROCESSOR_MAX_TOKENS}" "${benchmark_key}" "${model_key}" "processor_max_tokens")"
      resolved_max_frames="$(resolve_effective_value "${MAX_FRAMES}" "${benchmark_key}" "${model_key}" "max_frames")"
      resolved_max_resolution="$(resolve_effective_value "${MAX_RESOLUTION}" "${benchmark_key}" "${model_key}" "max_resolution")"
      resolved_max_new_tokens="$(resolve_effective_value "${MAX_NEW_TOKENS}" "${benchmark_key}" "${model_key}" "max_new_tokens")"
      resolved_temperature="$(resolve_effective_value "${TEMPERATURE}" "${benchmark_key}" "${model_key}" "temperature")"
      resolved_top_p="$(resolve_effective_value "${TOP_P}" "${benchmark_key}" "${model_key}" "top_p")"
      resolved_repetition_penalty="$(resolve_effective_value "${REPETITION_PENALTY}" "${benchmark_key}" "${model_key}" "repetition_penalty")"
      resolved_transfer_mode="$(resolve_effective_value "${TRANSFER_MODE}" "${benchmark_key}" "${model_key}" "transfer_mode")"
      resolved_measure_latency="$(resolve_effective_value "${MEASURE_LATENCY}" "${benchmark_key}" "${model_key}" "measure_latency")"
      resolved_measure_memory="$(resolve_effective_value "${MEASURE_MEMORY}" "${benchmark_key}" "${model_key}" "measure_memory")"
      resolved_measure_flops="$(resolve_effective_value "${MEASURE_FLOPS}" "${benchmark_key}" "${model_key}" "measure_flops")"
      resolved_save_visualizations="$(resolve_effective_value "${SAVE_VISUALIZATIONS}" "${benchmark_key}" "${model_key}" "save_visualizations")"
      resolved_vis_max_slices="$(resolve_effective_value "${VIS_MAX_SLICES}" "${benchmark_key}" "${model_key}" "vis_max_slices")"
      resolved_vis_sample_limit="$(resolve_effective_value "${VIS_SAMPLE_LIMIT}" "${benchmark_key}" "${model_key}" "vis_sample_limit")"

      cmd=(
        "${PYTHON_BIN}" -m carve.cli.run_benchmark
        --benchmark-key "${benchmark_key}"
        --model-key "${model_key}"
        --model-path "${model_path_resolved}"
        --method "${method}"
        --split "${SPLIT}"
        --limit "${LIMIT}"
        --seed "${SEED}"
        --batch-size "${resolved_batch_size}"
        --processor-max-tokens "${resolved_processor_max_tokens}"
        --max-frames "${resolved_max_frames}"
        --max-resolution "${resolved_max_resolution}"
        --max-new-tokens "${resolved_max_new_tokens}"
        --temperature "${resolved_temperature}"
        --top-p "${resolved_top_p}"
        --repetition-penalty "${resolved_repetition_penalty}"
        --transfer-mode "${resolved_transfer_mode}"
        --visualization-max-slices "${resolved_vis_max_slices}"
        --visualization-sample-limit "${resolved_vis_sample_limit}"
        --out-dir "${method_out}"
      )

      if [[ "${resolved_measure_latency}" == "1" ]]; then
        cmd+=(--measure-latency)
      fi
      if [[ "${resolved_measure_memory}" == "1" ]]; then
        cmd+=(--measure-memory)
      fi
      if [[ "${resolved_measure_flops}" == "1" ]]; then
        cmd+=(--measure-flops)
      fi
      if [[ "${resolved_save_visualizations}" == "1" ]]; then
        cmd+=(--save-visualizations)
      fi
      if [[ -n "${MANIFEST_JSON:-}" ]]; then
        cmd+=(--manifest-json "${MANIFEST_JSON}")
      fi
      if [[ -n "${IMAGE_ROOT:-}" ]]; then
        cmd+=(--image-root "${IMAGE_ROOT}")
      fi
      if [[ -n "${CONFIG_PATH:-}" ]]; then
        cmd+=(--config "${CONFIG_PATH}")
      fi

      echo "=================================================="
      echo "benchmark: ${benchmark_key}"
      echo "model:     ${model_key}"
      echo "method:    ${method}"
      echo "layout:    ${OUTPUT_LAYOUT}"
      echo "config:    ${DEFAULTS_CONFIG}"
      echo "batch:     ${resolved_batch_size}"
      echo "tokens:    ${resolved_processor_max_tokens}"
      echo "frames:    ${resolved_max_frames}"
      echo "res:       ${resolved_max_resolution}"
      echo "max_new:   ${resolved_max_new_tokens}"
      echo "rep_pen:   ${resolved_repetition_penalty}"
      echo "out_dir:   ${method_out}"
      echo "=================================================="

      if [[ -n "${EXTRA_ARGS}" ]]; then
        # shellcheck disable=SC2206
        extra_tokens=( ${EXTRA_ARGS} )
        cmd+=("${extra_tokens[@]}")
      fi

      "${cmd[@]}"
    done
  done
done

echo "All runs completed."
echo "Results saved under: ${OUT_ROOT}"
