#!/bin/bash
# The LAPE baseline on every benchmark for several models in one job, one worker per GPU; the workers of every job
# running it share the tasks through claim files, so helper jobs on other nodes can join.
#   1. per model, in the order given: the neurons (neurons.py work: recording per language, then identification),
#      MGSM (../mgsm_crosslingual/lape.py work: dev grid, selection, held-out test, analysis) and LCB
#      (../language_confusion/lape.py: dev grid, selection, test, analysis), until each is done or held elsewhere;
#   2. MMLU-ProX (../mmlu_prox/pilot.py --arms lape, with the options of the model's reported run), per model;
#   3. --main only: wait for (or take over) whatever the other workers still hold, then the MMLU-ProX analysis and
#      tests (pilot.py analyse, tests.py).
# Usage: run.sh [--main] <model>[:<HF_HUB_CACHE>] ...
# e.g. run.sh --main qwen3-32b gemma3-12b qwen3-8b llama-3.1-8b:$PWD/logs/hf_cache
set -u
cd "$(dirname "$0")/../../.."
E=src/experiments
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
main=0
[ "${1:-}" = --main ] && { main=1; shift; }
specs=("$@")

opts() {  # the MMLU-ProX options of the model's reported run (models.sh; Llama free-form, see README)
    [ "$1" = llama-3.1-8b ] && echo "--max-new 4096 --first-cap 2048" || echo "--format boxed --max-new 4096 --first-cap 2048"
}

on() {  # on <gpu> <spec> <command ...>: the command with the model's environment
    local gpu=$1 model cache
    IFS=: read -r model cache <<< "$2"
    shift 2
    env CUDA_VISIBLE_DEVICES=$gpu XL_MODEL=$model LCB_MODEL=$model HF_HUB_CACHE=${cache:-$HF_HUB_CACHE} "$@"
}

worker() {  # worker <gpu>
    local g=$1 spec model rc progress
    local -A mgsm=() lcb=()
    while [ $((${#mgsm[@]} + ${#lcb[@]})) -lt $((2 * ${#specs[@]})) ]; do  # 1. neurons, MGSM, LCB
        progress=0
        for spec in "${specs[@]}"; do
            model=${spec%%:*}
            on $g $spec python $E/lape/neurons.py work $model || echo "neurons.py work failed for $model"
            if [ -z "${mgsm[$spec]:-}" ]; then
                on $g $spec python $E/mgsm_crosslingual/lape.py work
                rc=$?
                case $rc in 0) mgsm[$spec]=1 ;; 2) progress=1 ;; 3) ;; *) echo "MGSM lape failed for $model ($rc)"; mgsm[$spec]=1 ;; esac
            fi
            if [ -z "${lcb[$spec]:-}" ]; then
                on $g $spec python $E/language_confusion/lape.py
                rc=$?
                case $rc in
                    0 | 2) lcb[$spec]=1 ;;
                    3) [ -e $E/lape/results/$model/masks/lape-5.pt ] && lcb[$spec]=1 ;;  # held by another worker
                    *) echo "LCB lape failed for $model ($rc)"; lcb[$spec]=1 ;;
                esac
            fi
        done
        [ $progress = 0 ] && sleep 60
    done
    for spec in "${specs[@]}"; do  # 2. MMLU-ProX
        model=${spec%%:*}
        on $g $spec python $E/mmlu_prox/pilot.py run --arms lape $(opts $model) --pairs all $([ $main = 1 ] || echo --helper) \
            || echo "MMLU-ProX lape failed for $model"
    done
    echo "[$(date '+%F %T')] worker on GPU $g: done"
}

n=$(nvidia-smi -L | wc -l)
for g in $(seq 0 $((n - 1))); do
    worker $g > "logs/lape_${SLURM_JOB_ID:-local}_gpu$g.out" 2>&1 &
done
wait
[ $main = 1 ] || exit 0
until_done() {  # until_done <ok exit codes> <command ...>: rerun while 3 (pending elsewhere); fail on other codes
    local ok=$1 rc
    shift
    while true; do
        "$@"
        rc=$?
        [[ " $ok " == *" $rc "* ]] && return 0
        [ $rc = 3 ] || { echo "failed ($rc): $*"; return 1; }
        sleep 60
    done
}
fail=0
for spec in "${specs[@]}"; do  # 3. whatever is left (a dead worker's), then the analyses
    model=${spec%%:*}
    until_done "0 2" on 0 $spec python $E/mgsm_crosslingual/lape.py work --main || fail=1
    until_done "0 2" on 0 $spec python $E/language_confusion/lape.py || fail=1
    { on 0 $spec python $E/mmlu_prox/pilot.py analyse $(opts $model) --pairs all \
        && on 0 $spec python $E/mmlu_prox/tests.py $(opts $model); } || { echo "MMLU-ProX analysis failed: $model"; fail=1; }
done
exit $fail
