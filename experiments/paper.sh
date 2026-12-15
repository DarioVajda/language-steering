#!/bin/bash
# The paper's generated tables and figures, from the results in experiments/results/ (CPU, seconds), into
# paper/figures/ (the paper's LaTeX source, not part of this repository).
# Usage: bash experiments/paper.sh
set -eu
cd "$(dirname "$0")/.."
for table in per_pair layer_sensitivity lcb forced_start validation; do
    python -m langsteer.paper.$table
done
