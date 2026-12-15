#!/bin/bash
# Section 5 and the appendix analyses, on MGSM (after mgsm.sh): teacher-forced KL to the native answer, the forced
# start, the logit lens, the FLORES subsets, agreement with the native question, and the decoding speed; then the
# checks over all models. GPUS: the GPUs to use (default 1). Outputs: experiments/results/mgsm/<model>/ and checks/.
# Usage: [GPUS=n] bash experiments/analysis.sh [models ...]   (default: the four models of the paper; the paper's
#        forced start is Llama-3.1-8B's)
set -eu
cd "$(dirname "$0")/.."
run="python -m langsteer.run --gpus ${GPUS:-1} ${*:+--models $*}"
one="python -m langsteer.run ${*:+--models $*}"   # once per model
$run analysis.kl work && $one analysis.analyse_kl                  # -> kl.json
python -m langsteer.run --gpus ${GPUS:-1} --models ${*:-llama-3.1-8b} analysis.forced_start work   # -> prefill.json
$run analysis.logit_lens work                                      # -> logit_lens.json
$run analysis.logit_lens_top5 work                                 # -> logit_lens_top5.json
$run analysis.flores_subsets work                                  # -> flores_subsets.json
$one analysis.agreement                                            # -> agreement.json (CPU)
python -m langsteer.run --models ${*:-llama-3.1-8b qwen3-8b gemma3-12b qwen3-32b} mgsm.speed   # one GPU, in turn
python -m langsteer.analysis.sensitivity                          # -> checks/sensitivity.json (CPU)
python -m langsteer.analysis.switch_check                         # -> checks/switch_check.json (CPU)
python -m langsteer.analysis.check_instructions                   # -> checks/instructions.json (NLLB-200, one GPU)
