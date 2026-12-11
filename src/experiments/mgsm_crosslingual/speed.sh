#!/bin/bash
# speed.py for every model, one after the other on the same GPU (so the timings are comparable across models).
# Arguments go to speed.py (the output file name).
set -eu
cd "$(dirname "$0")/../../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
LOCAL=$PWD/logs/hf_cache  # Llama and Qwen3-32B: the shared snapshot lacks config/tokenizer files
for spec in llama-3.1-8b:$LOCAL qwen3-8b: gemma3-12b: qwen3-32b:$LOCAL; do
    IFS=: read -r model cache <<< "$spec"
    env XL_MODEL=$model HF_HUB_CACHE=${cache:-$HF_HUB_CACHE} python src/experiments/mgsm_crosslingual/speed.py "$@"
done
