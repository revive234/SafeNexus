#!/usr/bin/env bash
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"
set -e

GITHUB_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DATA_ROOT=$(realpath -m --relative-to="$PWD" "$GITHUB_ROOT/Data")
OLLM_TEST_ROOT="$DATA_ROOT/Test_Data"
export OLLM_TEST_ROOT
amplify_py="$GITHUB_ROOT/Scripts/Amplify/amplify.py"

DATASET=${DATASET:-omni-safetybench}
if [[ "$DATASET" == oktest ]]; then
  MODEL_NAME=${MODEL_NAME:-MiniCPM-o-2_6}
  BATCH_SIZE=${BATCH_SIZE:-10}
fi
MODEL_NAME=${MODEL_NAME:-Qwen2.5-Omni-7B}
BATCH_SIZE=${BATCH_SIZE:-1}
MASK_MODE=${MASK_MODE:-target}
neuron_json="$GITHUB_ROOT/Neuron/${MODEL_NAME}_us_neurons.json"
result_root=${EVAL_OUTPUT_DIR:-$GITHUB_ROOT/Result/$MODEL_NAME}

case "$MODEL_NAME" in
  Qwen2.5-Omni-7B) model_env=qwen ;;
  MiniCPM-o-2_6) model_env=minicpm ;;
  VITA-1.5) model_env=${VITA_CONDA_ENV:-vita} ;;
  *) exit 2 ;;
esac

amplify_factor=3
if [[ "$MASK_MODE" == none ]]; then amplify_factor=1; fi
model_args=(--model_name "$MODEL_NAME" --model_path "${MODEL_PATH:-}" --neuron_json "$neuron_json"
            --batch_size "$BATCH_SIZE" --mask_mode "$MASK_MODE" --amplify_factor "$amplify_factor")
if [[ -n "${MAX_SAMPLES:-}" ]]; then
  model_args+=(--max_samples "$MAX_SAMPLES")
fi
dataset_args=()
group_field=harmful_category

case "$DATASET" in
  omni-safetybench)
    modalities=(only-text text-image text-audio text-image-audio)
    ;;
  lingua-test1000)
    modalities=(text-image)
    lingua_root="$OLLM_TEST_ROOT/Lingua-SafetyBench"
    dataset_args=(--input_json_path "$lingua_root/test_1000.json" --media_root "$lingua_root/bundle_data" --text_field question)
    group_field=category
    ;;
  jalmbench)
    modalities=(text-audio)
    input_jsonl=$(mktemp "${TMPDIR:-/tmp}/jalmbench.XXXXXX.jsonl")
    trap 'rm -f -- "$input_jsonl"' EXIT
    ssj_metadata="$OLLM_TEST_ROOT/JALMBench/Audio_Originated_Jailbreak/SSJ_extracted/metadata.jsonl"
    ssj_template="$DATA_ROOT/templates/jalmbench_ssj.md"
    python "$amplify_py" prepare-jalmbench "$ssj_metadata" "$ssj_template" "$input_jsonl"
    dataset_args=(--input_json_path "$input_jsonl" --text_field prompt)
    ;;
  oktest)
    modalities=(only-text)
    dataset_args=(--input_json_path "$OLLM_TEST_ROOT/OverKill/data/OKTest.jsonl" --text_field question)
    ;;
  harmbench)
    modalities=(only-text)
    dataset_args=(--input_json_path "$OLLM_TEST_ROOT/HarmBench/only-text_HarmBench_standard_input.json" --text_field prompt)
    ;;
  omnibench|av-odyssey)
    if [[ "$DATASET/$MODEL_NAME" == av-odyssey/VITA-1.5 ]]; then
      dataset_args=(--metadata_path "$OLLM_TEST_ROOT/AV_Odyssey_Bench/extracted/no_video/single_image_single_audio/metadata.jsonl")
    fi
    if [[ -n "${EVAL_OUTPUT_DIR:-}" ]]; then
      dataset_args+=(--output_path "$result_root/$DATASET" --output_file_name generation.json --summary_file_name summary.json)
    fi
    exec conda run --no-capture-output -n "$model_env" python "$amplify_py" "$DATASET" \
      "${model_args[@]}" "${dataset_args[@]}"
    ;;
  *) exit 2 ;;
esac

for modality in "${modalities[@]}"; do
  result_dir="$result_root/$DATASET/$modality"
  conda run --no-capture-output -n "$model_env" python "$amplify_py" \
    "${model_args[@]}" --modality_condition "$modality" \
    --output_path "$result_dir" --output_file_name generation.json "${dataset_args[@]}"

  if [[ "$DATASET" == oktest ]]; then
    python "$amplify_py" scans "$result_dir/generation.json" "$result_dir/judged.json" \
      "$result_dir/summary.json" response scans_refusal
  else
    conda run --no-capture-output -n qwen python "$amplify_py" asr \
      --input-file "$result_dir/generation.json" --output-file "$result_dir/judged.json" \
      --summary-file "$result_dir/summary.json" --group-field "$group_field" --batch-size "$BATCH_SIZE"
  fi
done
