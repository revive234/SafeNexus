#!/usr/bin/env bash
set -euo pipefail

CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

download_dataset() {
  local repository=$1 destination=$2
  shift 2
  hf download "$repository" "$@" --repo-type dataset --local-dir "$destination"
}

download_file() {
  local url=$1 destination=$2
  mkdir -p -- "$(dirname -- "$destination")"
  curl --fail --location --retry 3 --output "$destination.part" "$url"
  mv -- "$destination.part" "$destination"
}

# Match the Omni-SafetyBench source data used for the saved experiment splits.
download_dataset Leyiii/Omni-SafetyBench ./Omni-SafetyBench \
  --revision 9c092b8ab47ad613b6d79fd1bf97f9be90aa071c
download_dataset m-a-p/OmniBench ./OmniBench
download_dataset AV-Odyssey/AV_Odyssey_Bench ./AV_Odyssey_Bench
download_dataset AnonymousUser000/JALMBench ./JALMBench Audio_Originated_Jailbreak/SSJ.parquet
download_dataset zxl/audiobench_datasets ./audiobench_datasets
download_dataset OpenGVLab/MVBench ./MVBench
download_dataset HuggingFaceM4/MMBench ./MMBench data/test-00000-of-00001-147b3b3e74778350.parquet

download_file https://raw.githubusercontent.com/InvokerStark/OverKill/main/data/OKTest.csv \
  ./OverKill/data/OKTest.csv
download_file https://raw.githubusercontent.com/listen0425/Safety-Layers/master/Dataset/Finetune/Normal_dataset.json \
  ./Safety-Layers/Dataset/Finetune/Normal_dataset.json
download_file https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv \
  ./HarmBench/harmbench_behaviors_text_all.csv

# The publisher manages access to this repository.
download_dataset leaf-pear/Lingua-SafetyBench ./Lingua-SafetyBench

# SafeNexus uses the benign-query annotations and their videos for testing.
download_dataset BAAI/Video-SafetyBench ./Video-SafetyBench benign_data.json video.tar.gz
