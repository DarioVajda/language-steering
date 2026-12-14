#!/bin/bash
# speed.py for every model, one after the other on the same GPU (so the timings are comparable across models).
# Arguments go to speed.py (the output file name).
set -eu
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
for model in llama-3.1-8b qwen3-8b gemma3-12b qwen3-32b; do
    XL_MODEL=$model python -m experiments.mgsm.speed "$@"
done
