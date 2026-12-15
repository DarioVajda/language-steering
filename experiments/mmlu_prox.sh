#!/bin/bash
# MMLU-ProX (langsteer.mmlu_prox): every method at its setting chosen on MGSM (run mgsm.sh and lape.sh first), all
# 110 pairs, up to 2048 new tokens and the capped answers continued to 4096; Llama-3.1-8B is scored free-form, the
# other models ask for \boxed{X}. Then the analysis and the tests. GPUS: the GPUs to use (default 1).
# Every output goes to experiments/results/mmlu_prox/<model>/.
# Usage: [GPUS=n] bash experiments/mmlu_prox.sh [models ...]   (default: the four models of the paper)
set -eu
cd "$(dirname "$0")/.."
arms=cot,instruction,instruction_steer_prompt,instruction_en,recover,instruction_target,instruction_prefill
arms=$arms,instruction_steer_prompt_prefill,lape,recover_prefill,lape_prefill
for m in ${*:-llama-3.1-8b qwen3-8b gemma3-12b qwen3-32b}; do
    opts="--pairs all --max-new 4096 --first-cap 2048"
    [ $m = llama-3.1-8b ] || opts="$opts --format boxed"
    a=$arms
    [ $m = gemma3-12b ] && a=$a,instruction_system   # Gemma's prompt variant chosen on MGSM dev
    python -m langsteer.run --gpus ${GPUS:-1} --models $m mmlu_prox.experiment work $opts --arms $a
    python -m langsteer.run --models $m mmlu_prox.experiment analyse $opts    # -> pilot_4096_from2048[_boxed]_all.json
    python -m langsteer.run --models $m mmlu_prox.tests ${opts#--pairs all }  # -> ..._tests.json
done
