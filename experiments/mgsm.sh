#!/bin/bash
# MGSM (langsteer.mgsm): our steering arms and the instruction, the prompt variants, the baselines and the tests.
# Each line runs one study for every model given, on GPUS GPUs (default 1), and resumes from what exists; the LAPE
# runs need the neurons of lape.sh. Every output goes to experiments/results/mgsm/<model>/.
# Usage: [GPUS=n] bash experiments/mgsm.sh [models ...]   (default: the four models of the paper)
set -eu
cd "$(dirname "$0")/.."
run="python -m langsteer.run --gpus ${GPUS:-1} ${*:+--models $*}"
one="python -m langsteer.run ${*:+--models $*}"   # once per model (CPU)
$run mgsm.steering work                              # vectors, dev grid, selection, test -> summary.json
$run mgsm.prompt_variants work --arms instruction_target,instruction_prefill,instruction_steer_prompt_prefill
$run mgsm.baselines work --method recover            # ReCoVeR -> recover.json
$run mgsm.baselines work --method lape               # LAPE -> lape.json
$run mgsm.baselines_prefill work                     # both with the answer prefilled -> baselines_prefill.json
for cmd in main_tests native_tests robustness; do    # the paired tests and the failing pairs (CPU)
    $one mgsm.$cmd
done
python -m langsteer.mgsm.strength_tradeoff          # the strength trade-off of Fig. 2 (CPU)
