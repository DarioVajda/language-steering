#!/bin/bash
# The Language Confusion Benchmark (langsteer.lcb): the 14-language pilot, our steering (all-token and prompt-only,
# per language and shared), ReCoVeR and LAPE (LAPE after lape.sh), on GPUS GPUs (default 1).
# Every output goes to experiments/results/lcb/<model>/.
# Usage: [GPUS=n] bash experiments/lcb.sh [models ...]   (default: the four models of the paper)
set -eu
cd "$(dirname "$0")/.."
run="python -m langsteer.run --gpus ${GPUS:-1} ${*:+--models $*}"
$run lcb.steering work                               # -> summary_pilot.json, summary.json, summary_prompt.json
$run lcb.baselines work --method recover             # -> summary_recover.json
$run lcb.baselines work --method lape                # -> summary_lape.json
