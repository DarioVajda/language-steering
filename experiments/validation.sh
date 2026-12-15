#!/bin/bash
# The audit of our language check and answer parser against an LLM judge (App. D.5), after mgsm.sh, lape.sh and
# mmlu_prox.sh: draw the samples, label them with gpt-oss-120b (one node; GPUs with about 80 GB or more), compare.
# Outputs: experiments/results/validation/.
# Usage: bash experiments/validation.sh
set -eu
cd "$(dirname "$0")/.."
python -m langsteer.validation.sample              # -> sample_lang.jsonl, sample_parser.jsonl, parser_routes.json
python -m langsteer.validation.judge lang parser   # -> judge_lang.jsonl, judge_parser.jsonl (resumable)
python -m langsteer.validation.analyse             # -> summary.json
