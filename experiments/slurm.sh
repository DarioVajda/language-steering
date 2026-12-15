#!/bin/bash
# Submit one of this folder's scripts as a Slurm job on one node with <gpus> GPUs; its output goes to logs/.
# Anything specific to a cluster (account, partition, GPU type, a container) goes in the sbatch options, before --.
# Usage: bash experiments/slurm.sh <gpus> [sbatch options --] <script> [models ...]
# e.g.   bash experiments/slurm.sh 4 -A myaccount -t 24:00:00 -- mgsm.sh llama-3.1-8b
set -eu
cd "$(dirname "$0")/.."
gpus=$1
shift
opts=()
if [[ " $* " == *" -- "* ]]; then
    while [ "$1" != -- ]; do opts+=("$1"); shift; done
    shift
fi
script=$1
shift
mkdir -p logs
sbatch --nodes 1 --gres "gpu:$gpus" -J "${script%.sh}" -o "logs/%x_%j.out" "${opts[@]}" \
    --wrap "GPUS=$gpus bash experiments/$script $*"
