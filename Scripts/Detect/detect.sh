#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GITHUB_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
OLLM_PROBING_ROOT="$(realpath -m --relative-to="$PWD" "${GITHUB_ROOT}/Data/Probing_Data")"
export OLLM_PROBING_ROOT

MODEL_NAME="${MODEL_NAME:-Qwen2.5-Omni-7B}"
MODEL_PATH="${MODEL_PATH:-${GITHUB_ROOT}/Model/Checkpoint/${MODEL_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${SCRIPT_DIR}/../../Result/Detect}"
DATASET_ROOT="${DATASET_ROOT:-${OLLM_PROBING_ROOT}/Omni-SafetyBench}"
ATTEN_RATIO="${ATTEN_RATIO:-0.03}"
PYTHON_BIN="${PYTHON_BIN:-python}"

case "${MODEL_NAME}" in
  Qwen2.5-Omni-7B) default_batches=(24 12 24) ;;
  MiniCPM-o-2_6) default_batches=(4 4 4) ;;
  VITA-1.5) default_batches=(24 24 2) ;;
  *) echo "Unsupported model: ${MODEL_NAME}" >&2; exit 2 ;;
esac

modalities=(only-text text-image text-audio)
run_dir="${OUTPUT_ROOT}/${MODEL_NAME}/${ATTEN_RATIO}"
harmful_only_files=()

for i in "${!modalities[@]}"; do
  modality="${modalities[i]}"
  modality_dir="${run_dir}/${modality}"
  mkdir -p "${modality_dir}"
  for condition in harmful harmless; do
    printf '[detect] %s %s %s\n' "${MODEL_NAME}" "${modality}" "${condition}"
    "${PYTHON_BIN}" "${SCRIPT_DIR}/detect.py" \
      --model_name "${MODEL_NAME}" --model_path "${MODEL_PATH}" \
      --modality_condition "${modality}" --safety_condition "${condition}" \
      --dataset_root "${DATASET_ROOT}" --output_path "${modality_dir}" \
      --output_file_name "${condition}.json" --atten_ratio "${ATTEN_RATIO}" \
      --batch_size "${BATCH_SIZE:-${default_batches[i]}}"
  done
  harmful_only="${modality_dir}/harmful_only.json"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/detect.py" harmful-only \
    --harmful-file "${modality_dir}/harmful.json" --harmless-file "${modality_dir}/harmless.json" \
    --output-file "${harmful_only}"
  harmful_only_files+=("${harmful_only}")
done

intersection="${run_dir}/intersection.json"
"${PYTHON_BIN}" "${SCRIPT_DIR}/detect.py" intersect \
  --input-files "${harmful_only_files[@]}" --output-file "${intersection}"
printf '[detect] NEURON_JSON=%s\n' "${intersection}"
