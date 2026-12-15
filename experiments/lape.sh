#!/bin/bash
# The LAPE neurons (lape.identify): MLP activations over 10 M Wikipedia tokens per language, then the identification.
# Needed by the LAPE runs of mgsm.sh, lcb.sh and mmlu_prox.sh. GPUS: the GPUs to use (default 1).
# Usage: [GPUS=n] bash experiments/lape.sh [models ...]   (default: the four models of the paper)
set -eu
cd "$(dirname "$0")/.."
run="python -m langsteer.run --gpus ${GPUS:-1} ${*:+--models $*}"
python -m lape.identify download                     # the Wikipedia corpus (about 4 GB)
$run lape.identify work                              # -> experiments/results/lape/<model>/
