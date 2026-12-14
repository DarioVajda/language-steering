#!/bin/bash
# The baselines with the prefill (recover_prefill, lape_prefill) on MGSM and MMLU-ProX for several models in one job,
# one worker per GPU; the workers of every job running it share the tasks through claim files, so a helper job on
# another node takes only what no one else holds.
#   1. MGSM, per model in the order given: baselines_prefill.py work (the test units of both arms)
#   2. MMLU-ProX, per model: experiments/mmlu_prox/pilot.py run --arms recover_prefill,lape_prefill with the options of the
#      model's reported run (stage 1, then the capped responses continued in stage 2), all 110 pairs
#   3. --main only: wait for (or take over) whatever the other workers still hold, then the analyses:
#      baselines_prefill.py, main_tests.py, pilot.py analyse and experiments/mmlu_prox/tests.py
# Usage: baselines_prefill.sh [--main] <model>[:<HF_HUB_CACHE>] ...
# e.g. baselines_prefill.sh --main qwen3-32b gemma3-12b qwen3-8b llama-3.1-8b
set -u
cd "$(dirname "$0")/../.."
ARMS=recover_prefill,lape_prefill
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
main=0
[ "${1:-}" = --main ] && { main=1; shift; }
specs=("$@")

opts() {  # the MMLU-ProX options of the model's reported run (as in experiments/lape/run.sh; Llama free-form)
    [ "$1" = llama-3.1-8b ] && echo "--max-new 4096 --first-cap 2048" || echo "--format boxed --max-new 4096 --first-cap 2048"
}

on() {  # on <gpu> <spec> <command ...>: the command with the model's environment
    local gpu=$1 model cache
    IFS=: read -r model cache <<< "$2"
    shift 2
    env CUDA_VISIBLE_DEVICES=$gpu XL_MODEL=$model HF_HUB_CACHE=${cache:-$HF_HUB_CACHE} "$@"
}

worker() {  # worker <gpu>
    local g=$1 spec model rc
    for spec in "${specs[@]}"; do  # 1. MGSM
        model=${spec%%:*}
        echo "[$(date '+%F %T')] MGSM $model"
        on $g $spec python -m experiments.mgsm.baselines_prefill work
        rc=$?
        [ $rc = 0 ] || [ $rc = 2 ] || echo "[$(date '+%F %T')] MGSM failed for $model ($rc)"
    done
    for spec in "${specs[@]}"; do  # 2. MMLU-ProX
        model=${spec%%:*}
        echo "[$(date '+%F %T')] MMLU-ProX $model"
        on $g $spec python -m experiments.mmlu_prox.pilot run --arms $ARMS $(opts $model) --pairs all \
            $([ $main = 1 ] || echo --helper) || echo "[$(date '+%F %T')] MMLU-ProX failed for $model"
    done
    echo "[$(date '+%F %T')] worker on GPU $g: done"
}

n=$(nvidia-smi -L | wc -l)
for g in $(seq 0 $((n - 1))); do
    worker $g > "logs/baselines_prefill_${SLURM_JOB_ID:-local}_gpu$g.out" 2>&1 &
done
wait
[ $main = 1 ] || exit 0
until_done() {  # until_done <command ...>: rerun while 3 (units running elsewhere); fail on other codes
    local rc
    while true; do
        "$@"
        rc=$?
        [ $rc = 0 ] || [ $rc = 2 ] && return 0
        [ $rc = 3 ] || { echo "failed ($rc): $*"; return 1; }
        sleep 60
    done
}
fail=0
for spec in "${specs[@]}"; do  # 3. whatever is left (a dead worker's), then the analyses
    model=${spec%%:*}
    echo "[$(date '+%F %T')] analyses: $model"
    { until_done on 0 $spec python -m experiments.mgsm.baselines_prefill work --main \
        && on 0 $spec python -m experiments.mgsm.main_tests; } || { echo "MGSM analysis failed: $model"; fail=1; }
    { on 0 $spec python -m experiments.mmlu_prox.pilot run --arms $ARMS $(opts $model) --pairs all \
        && on 0 $spec python -m experiments.mmlu_prox.pilot analyse $(opts $model) --pairs all \
        && on 0 $spec python -m experiments.mmlu_prox.tests $(opts $model); } || { echo "MMLU-ProX analysis failed: $model"; fail=1; }
done
echo "[$(date '+%F %T')] all done (failures: $fail)"
exit $fail
