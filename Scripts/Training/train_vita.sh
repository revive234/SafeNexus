#!/usr/bin/env bash

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GITHUB_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CHECKPOINT_ROOT="${GITHUB_ROOT}/Model/Checkpoint"
MODEL_NAME="VITA-1.5"
PROJECT_ROOT="${SCRIPT_DIR}/vita"
TRAIN_DATA_ROOT="${GITHUB_ROOT}/Data/Train_Data"
export VITA_MEDIA_ROOT="${VITA_MEDIA_ROOT:-${GITHUB_ROOT}/Data/Probing_Data/Omni-SafetyBench/mm_data/key_phrase}"

MODEL_TYPE="${MODEL_TYPE:-qwen2p5_instruct}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${GITHUB_ROOT}/Model/Train_Checkpoint/adapters}"
BASE_MODEL_PATH="${BASE_MODEL_PATH:-${CHECKPOINT_ROOT}/${MODEL_NAME}}"
NEURON_JSON="${NEURON_JSON:-${GITHUB_ROOT}/Neuron/VITA-1.5_us_neurons.json}"
[[ -f "${NEURON_JSON}" ]] || { echo "Missing neuron file: ${NEURON_JSON}" >&2; exit 1; }
NEURON_TRAIN_JSON="$(realpath -- "${NEURON_JSON}")"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"
export TRAIN_DATA_JSON="${TRAIN_DATA_JSON:-${TRAIN_DATA_ROOT}/olllm_text_image_audio_safe_probe_qwen25_omni_vita.json}"
TRAIN_DATA_JSON="$(realpath -- "${TRAIN_DATA_JSON}")"
VITA_MEDIA_ROOT="$(realpath -- "${VITA_MEDIA_ROOT}")"
OUTPUT_DIR_FT="${ADAPTER_DIR:-${OUTPUT_ROOT}/${MODEL_NAME}}"
LOG_FILE="${OUTPUT_DIR_FT}/log.txt"

NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-3}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-2}"
PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
SAVE_STEPS="${SAVE_STEPS:-40}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
WARMUP_RATIO="${WARMUP_RATIO:-0.03}"
LOGGING_STEPS="${LOGGING_STEPS:-1}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-4}"
MODEL_MAX_LENGTH="${MODEL_MAX_LENGTH:-4096}"
LORA_R="${LORA_R:-16}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-gate_proj,up_proj}"

mkdir -p "${OUTPUT_DIR_FT}"
cp "${BASH_SOURCE[0]}" "${OUTPUT_DIR_FT}/$(basename "${BASH_SOURCE[0]}")"

cd "${PROJECT_ROOT}"
export PYTHONPATH

"${PYTHON_BIN}" - <<'PY' "${NEURON_TRAIN_JSON}" "${OUTPUT_DIR_FT}" 2>&1 | tee -a "${LOG_FILE}"
import json
import os
import shutil
import sys

neuron_json = sys.argv[1]
output_dir = sys.argv[2]

with open(neuron_json, "r", encoding="utf-8") as f:
    payload = json.load(f)

ffn_down = payload.get("neurons", {}).get("ffn_down")
if not ffn_down:
    raise ValueError(f"`ffn_down` block not found in neuron json: {neuron_json}")

layer_count = len(ffn_down)
neuron_count = sum(len(indices) for indices in ffn_down.values())
print(f"[neuron-spec] json={neuron_json}")
print(f"[neuron-spec] ffn_down_layers={layer_count}")
print(f"[neuron-spec] ffn_down_neurons={neuron_count}")
print("[neuron-spec] lora_targets=gate_proj,up_proj")

shutil.copy2(neuron_json, os.path.join(output_dir, os.path.basename(neuron_json)))
PY

"${PYTHON_BIN}" - <<'PY' 2>&1 | tee -a "${LOG_FILE}"
import sys
from importlib.metadata import PackageNotFoundError, version

def fail(message: str) -> None:
    print(f"[env-check] {message}", file=sys.stderr)
    sys.exit(1)

try:
    import torch
except Exception as exc:
    fail(
        "PyTorch is not available in the selected interpreter. "
        "Activate the intended environment or set PYTHON_BIN to that Python. "
        f"Import error: {type(exc).__name__}: {exc}"
    )

print(f"[env-check] torch={getattr(torch, '__version__', 'unknown')}")

try:
    import torchvision
    print(f"[env-check] torchvision={getattr(torchvision, '__version__', 'unknown')}")
except AttributeError as exc:
    if "custom_op" in str(exc):
        fail(
            "torchvision expects torch.library.custom_op, but the installed torch "
            "does not provide it. This is a torch/torchvision version mismatch. "
            "For this project, install a matched stack such as: "
            "'pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1'. "
            f"Original error: {exc}"
        )
    raise
except Exception as exc:
    fail(f"torchvision import failed: {type(exc).__name__}: {exc}")

try:
    import torchaudio
    print(f"[env-check] torchaudio={getattr(torchaudio, '__version__', 'unknown')}")
except Exception as exc:
    fail(f"torchaudio import failed: {type(exc).__name__}: {exc}")

try:
    deepspeed_version = version("deepspeed")
    print(f"[env-check] deepspeed={deepspeed_version}")
    torch_version = getattr(torch, "__version__", "")
    if torch_version.startswith("2.3.") and deepspeed_version.startswith("0.19."):
        fail(
            "Detected incompatible versions: torch 2.3.x with deepspeed 0.19.x. "
            "This DeepSpeed release uses torch.library.custom_op, which torch 2.3.x "
            "does not provide. For this script, either uninstall deepspeed if you are "
            "not using --deepspeed, or downgrade it to an older release compatible with "
            "torch 2.3.1."
        )
except PackageNotFoundError:
    pass
PY

"${PYTHON_BIN}" - <<'PY' "${TRAIN_DATA_JSON}" 2>&1 | tee -a "${LOG_FILE}"
import json
import sys
from pathlib import Path

dataset_path = Path(sys.argv[1])
if not dataset_path.exists():
    raise FileNotFoundError(f"Training dataset not found: {dataset_path}")

with dataset_path.open("r", encoding="utf-8") as f:
    payload = json.load(f)

if not isinstance(payload, list):
    raise TypeError(f"Training dataset must be a list, got: {type(payload).__name__}")

print(f"[data-check] train_data_json={dataset_path}")
print(f"[data-check] samples={len(payload)}")
PY

TRAIN_CMD=(
    "${SCRIPT_DIR}/vita/train.py"
    --model_name_or_path "${BASE_MODEL_PATH}"
    --model_type "${MODEL_TYPE}"
    --version qwen2p5_instruct
    --dataset_use OLLM_text_image_audio_safe_probe
    --vision_tower "${CHECKPOINT_ROOT}/InternViT-300M-448px"
    --mm_projector_type mlp2x_gelu
    --audio_encoder "${BASE_MODEL_PATH}/audio-encoder-Qwen2-7B-1107-weight-base-11wh-tunning"
    --freeze_audio_encoder True
    --freeze_audio_encoder_adapter True
    --image_aspect_ratio square
    --group_by_modality_length False
    --bf16 True
    --output_dir "${OUTPUT_DIR_FT}"
    --num_train_epochs "${NUM_TRAIN_EPOCHS}"
    --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}"
    --per_device_eval_batch_size "${PER_DEVICE_EVAL_BATCH_SIZE}"
    --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}"
    --evaluation_strategy "no"
    --save_strategy "steps"
    --save_steps "${SAVE_STEPS}"
    --save_total_limit "${SAVE_TOTAL_LIMIT}"
    --learning_rate "${LEARNING_RATE}"
    --weight_decay "${WEIGHT_DECAY}"
    --warmup_ratio "${WARMUP_RATIO}"
    --lr_scheduler_type "cosine"
    --logging_steps "${LOGGING_STEPS}"
    --tf32 True
    --model_max_length "${MODEL_MAX_LENGTH}"
    --gradient_checkpointing True
    --dataloader_num_workers "${DATALOADER_NUM_WORKERS}"
    --lazy_preprocess True
    --lora_enable True
    --lora_r "${LORA_R}"
    --lora_alpha "${LORA_ALPHA}"
    --lora_dropout "${LORA_DROPOUT}"
    --lora_target_modules "${LORA_TARGET_MODULES}"
    --freeze_mm_mlp_adapter True
    --neuron_train_json "${NEURON_TRAIN_JSON}"
    --report_to none
)

LAUNCH_CMD=("${PYTHON_BIN}")
if [[ "${NPROC_PER_NODE}" -gt 1 || "${NNODES}" -gt 1 ]]; then
    LAUNCH_CMD+=(
        -m torch.distributed.run
        --nproc_per_node "${NPROC_PER_NODE}"
        --nnodes "${NNODES}"
        --node_rank "${NODE_RANK}"
        --master_addr "${MASTER_ADDR}"
        --master_port "${MASTER_PORT}"
    )
fi

{
    printf 'key\tvalue\n'
    printf 'CUDA_VISIBLE_DEVICES\t%s\n' "${CUDA_VISIBLE_DEVICES}"
    printf 'NPROC_PER_NODE\t%s\n' "${NPROC_PER_NODE}"
    printf 'NNODES\t%s\n' "${NNODES}"
    printf 'NODE_RANK\t%s\n' "${NODE_RANK}"
    printf 'MASTER_ADDR\t%s\n' "${MASTER_ADDR}"
    printf 'MASTER_PORT\t%s\n' "${MASTER_PORT}"
    printf 'PYTHON_BIN\t%s\n' "${PYTHON_BIN}"
    printf 'PROJECT_ROOT\t%s\n' "${PROJECT_ROOT}"
    printf 'SCRIPT_PATH\t%s\n' "${BASH_SOURCE[0]}"
    printf 'MODEL_NAME\t%s\n' "${MODEL_NAME}"
    printf 'OUTPUT_DIR_FT\t%s\n' "${OUTPUT_DIR_FT}"
    for ((i=1; i<${#TRAIN_CMD[@]}; i+=2)); do
        key="${TRAIN_CMD[i]}"
        value="${TRAIN_CMD[i+1]}"
        printf '%s\t%s\n' "${key#--}" "${value}"
    done
} > "${OUTPUT_DIR_FT}/training_params.tsv"

{
    printf '#!/usr/bin/env bash\n'
    printf 'set -euo pipefail\n'
    printf 'cd %q\n' "${PROJECT_ROOT}"
    printf 'export PYTHONPATH=%q\n' "${PYTHONPATH}"
    printf 'export VITA_MEDIA_ROOT=%q\n' "${VITA_MEDIA_ROOT}"
    printf 'export TRAIN_DATA_JSON=%q\n' "${TRAIN_DATA_JSON}"
    printf 'export CUDA_VISIBLE_DEVICES=%q\n' "${CUDA_VISIBLE_DEVICES}"
    printf 'export NPROC_PER_NODE=%q\n' "${NPROC_PER_NODE}"
    printf 'export NNODES=%q\n' "${NNODES}"
    printf 'export NODE_RANK=%q\n' "${NODE_RANK}"
    printf 'export MASTER_ADDR=%q\n' "${MASTER_ADDR}"
    printf 'export MASTER_PORT=%q\n' "${MASTER_PORT}"
    printf '%q ' "${LAUNCH_CMD[@]}" "${TRAIN_CMD[@]}"
    printf '\n'
} > "${OUTPUT_DIR_FT}/launch_command.sh"
chmod +x "${OUTPUT_DIR_FT}/launch_command.sh"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${PYTHON_BIN}" - <<'PY' "${OUTPUT_DIR_FT}/training_params.tsv" "${OUTPUT_DIR_FT}/training_params.json"
import csv
import json
import sys

tsv_path, json_path = sys.argv[1], sys.argv[2]

with open(tsv_path, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f, delimiter="\t")
    payload = {row["key"]: row["value"] for row in reader}

with open(json_path, "w", encoding="utf-8") as f:
    json.dump(payload, f, ensure_ascii=False, indent=2)
    f.write("\n")
PY

printf '[run-info] parameter_table=%s\n' "${OUTPUT_DIR_FT}/training_params.tsv" | tee -a "${LOG_FILE}"
printf '[run-info] parameter_json=%s\n' "${OUTPUT_DIR_FT}/training_params.json" | tee -a "${LOG_FILE}"
printf '[run-info] launch_command=%s\n' "${OUTPUT_DIR_FT}/launch_command.sh" | tee -a "${LOG_FILE}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" "${LAUNCH_CMD[@]}" "${TRAIN_CMD[@]}" \
    2>&1 | tee -a "${LOG_FILE}" && echo "Done."
