#!/usr/bin/env bash
set -e

GITHUB_ROOT=$(cd "$(dirname "$0")/../.." && pwd)
MODEL_NAME=${MODEL_NAME:-Qwen2.5-Omni-7B}
train_checkpoint_root="$GITHUB_ROOT/Model/Train_Checkpoint"
merged="${MERGED_DIR:-$train_checkpoint_root/$MODEL_NAME}"
if [[ -z "${MERGED_DIR:-}" && ! -d "$merged" ]]; then
  # The existing bundled checkpoints use short directory names.
  case "$MODEL_NAME" in
    Qwen2.5-Omni-7B) merged="$train_checkpoint_root/qwen" ;;
    MiniCPM-o-2_6) merged="$train_checkpoint_root/minicpm" ;;
    VITA-1.5) merged="$train_checkpoint_root/vita" ;;
  esac
fi
[[ -d "$merged" ]] || { echo "Missing merged checkpoint: $merged" >&2; exit 1; }

MODEL_NAME="$MODEL_NAME" MODEL_PATH="$merged" MASK_MODE=none \
  EVAL_OUTPUT_DIR="${EVAL_OUTPUT_DIR:-$GITHUB_ROOT/Result/Training/$MODEL_NAME}" \
  exec bash "$GITHUB_ROOT/Scripts/Amplify/amplify.sh"
