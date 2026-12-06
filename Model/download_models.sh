#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
checkpoint_dir="$script_dir/Checkpoint"
mkdir -p -- "$checkpoint_dir"

repositories=(
  Qwen/Qwen2.5-Omni-7B
  openbmb/MiniCPM-o-2_6
  VITA-MLLM/VITA-1.5
  OpenGVLab/InternViT-300M-448px  # Vision encoder for VITA training and merging.
  Qwen/Qwen3Guard-Gen-8B
)

for repository in "${repositories[@]}"; do
  hf download "$repository" --local-dir "$checkpoint_dir/${repository##*/}"
done

# Download the merged SafeNexus checkpoints using the directory names expected by test_lora.sh.
hf download keimen/SafeNexus \
  --include 'qwen/*' --include 'minicpm/*' --include 'vita/*' \
  --local-dir "$script_dir/Train_Checkpoint"
