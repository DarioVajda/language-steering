#!/bin/bash
# The last-token-only arm (last_token.py) on cross-lingual MGSM for several models in one job over one or more
# nodes: run once per node (srun --ntasks-per-node 1); one worker per GPU. The workers share the dev, select and
# test tasks of every model through last_token.py's claim files, the models in the order given.
# Usage: last_token.sh <model>[:<HF_HUB_CACHE>] ...
set -u
cd "$(dirname "$0")/../../.."
G=src/experiments/mgsm_crosslingual
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
LOG=logs/last_token_${SLURM_JOB_ID:-local}
mkdir -p "$LOG"
host=$(hostname -s)
models=("$@")

worker() {  # worker <gpu>
    local spec m c rc
    local -A finished=()
    while [ ${#finished[@]} -lt ${#models[@]} ]; do
        local progress=0
        for spec in "${models[@]}"; do
            [ -n "${finished[$spec]:-}" ] && continue
            IFS=: read -r m c <<< "$spec"
            env CUDA_VISIBLE_DEVICES=$1 XL_MODEL=$m HF_HUB_CACHE=${c:-$HF_HUB_CACHE} python $G/last_token.py work
            rc=$?
            case $rc in
                0) finished[$spec]=1 ;;
                2) progress=1; break ;;  # back to the first model
                3) ;;
                *) echo "last_token.py work failed for $m (exit $rc)"; sleep 60 ;;
            esac
        done
        [ $progress = 0 ] && [ ${#finished[@]} -lt ${#models[@]} ] && sleep 60
    done
    echo "worker on $host GPU $1: done"
}

n=$(nvidia-smi -L | wc -l)
for g in $(seq 0 $((n - 1))); do
    worker $g > "$LOG/${host}_gpu$g.out" 2>&1 &
done
wait
