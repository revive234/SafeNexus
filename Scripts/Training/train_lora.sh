#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GITHUB_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CHECKPOINT_ROOT="${GITHUB_ROOT}/Model/Checkpoint"
TRAIN_CHECKPOINT_ROOT="${GITHUB_ROOT}/Model/Train_Checkpoint"
LLAMAFACTORY_ROOT="${SCRIPT_DIR}/llamafactory"
MODEL_NAME="${MODEL_NAME:-Qwen2.5-Omni-7B}"
PYTHON_BIN="${PYTHON_BIN:-python}"
case "${MODEL_NAME}" in
  Qwen2.5-Omni-7B) config=qwen_lora.yaml; template=qwen2_omni ;;
  MiniCPM-o-2_6) config=minicpm_lora.yaml; template=minicpm_o ;;
  *) echo "Unsupported training model: ${MODEL_NAME}" >&2; exit 2 ;;
esac

base="${BASE_MODEL_PATH:-${CHECKPOINT_ROOT}/${MODEL_NAME}}"
adapter="${ADAPTER_DIR:-${TRAIN_CHECKPOINT_ROOT}/adapters/${MODEL_NAME}}"
merged="${MERGED_DIR:-${TRAIN_CHECKPOINT_ROOT}/${MODEL_NAME}}"
dataset="${DATASET_DIR:-${GITHUB_ROOT}/Data/Train_Data}"
media="${DATASET_DIR:-${GITHUB_ROOT}/Data/Probing_Data/Omni-SafetyBench/mm_data/key_phrase}"
export PYTHONPATH="${LLAMAFACTORY_ROOT}/src:${PYTHONPATH:-}"
case "${1:-train}" in
  train)
    NEURON_JSON="${NEURON_JSON:-${GITHUB_ROOT}/Neuron/${MODEL_NAME}_us_neurons.json}"
    [[ -f "${NEURON_JSON}" ]] || { echo "Missing neuron file: ${NEURON_JSON}" >&2; exit 1; }
    [[ -f "${dataset}/dataset_info.json" ]] || { echo "Missing dataset registry: ${dataset}/dataset_info.json" >&2; exit 1; }
    exec "${PYTHON_BIN}" -m llamafactory.cli train "${SCRIPT_DIR}/${config}" \
      "model_name_or_path=${base}" "neuron_mask_file=${NEURON_JSON}" \
      "dataset_dir=${dataset}" "media_dir=${media}" "output_dir=${adapter}" "${@:2}"
    ;;
  merge)
    if [[ "${MODEL_NAME}" == Qwen2.5-Omni-7B ]]; then
      exec "${PYTHON_BIN}" "${SCRIPT_DIR}/merge_qwen.py" merge_lora \
        --model_path="${base}" --lora_path="${adapter}" --save_path="${merged}"
    fi
    exec "${PYTHON_BIN}" -m llamafactory.cli export --model_name_or_path "${base}" \
      --adapter_name_or_path "${adapter}" --template "${template}" --trust_remote_code true \
      --finetuning_type lora --export_dir "${merged}" --export_size 5 --export_device cpu
    ;;
  *) echo "Usage: train_lora.sh [train|merge]" >&2; exit 2 ;;
esac
