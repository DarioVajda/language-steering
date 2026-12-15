#!/bin/bash
# The ablation of POLS (Table 2, App. A): our vector at every layer, all-token and prompt-only, on MGSM and LCB, and
# steering the last prompt token only; then the tables. After mgsm.sh and lcb.sh. GPUS: the GPUs to use (default 1).
# Usage: [GPUS=n] bash experiments/ablation.sh [models ...]
#        (default: Llama-3.1-8B and Qwen3-8B for the every-layer arms, as in the paper, and all four for the last token)
set -eu
cd "$(dirname "$0")/.."
models="${*:-llama-3.1-8b qwen3-8b}"
run="python -m langsteer.run --gpus ${GPUS:-1} --models $models"
one="python -m langsteer.run --models $models"   # once per model
$one pols.check                                       # the several-layer path of the hook (seconds)
for method in every_steer every_steer_prompt; do
    $run mgsm.baselines work --method $method          # -> experiments/results/mgsm/<model>/<method>.json
    $run lcb.baselines work --method $method           # -> experiments/results/lcb/<model>/summary_<method>.json
done
$one mgsm.ablation                                    # -> ablation.json
$one lcb.ablation                                     # -> summary_ablation.json
python -m langsteer.run --gpus ${GPUS:-1} ${*:+--models $*} mgsm.last_token work   # -> last_token.json
