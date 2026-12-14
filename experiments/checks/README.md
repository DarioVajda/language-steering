# Checks

One-off checks of the implementation, and of claims made in the paper's appendix. None is needed to reproduce the
tables. Each script's docstring says what it checks and how to run it.

| Script | What it checks | Output |
| --- | --- | --- |
| [`recover_check.py`](recover_check.py) | our ReCoVeR matches the authors' code (hooks, vectors, their LCB numbers); needs a clone of `hSterz/recover` | `../mgsm/results/<model>/recover_check_*.json` |
| [`lape_check.py`](lape_check.py) | `pols.lape` gives bit-identical MLP outputs to CLaS-Bench's code; needs a clone of it | printed |
| [`every_layer_check.py`](every_layer_check.py) | the several-layer path of `Model.generate`, given one layer, generates exactly what the one-layer path did (run by `../mgsm/every_layer.sh`) | printed |
| [`check_instructions.py`](check_instructions.py) | the 100 non-English instructions, back-translated with NLLB-200 and labelled by fastText | `results/instructions.json` |
| [`switch_check.py`](switch_check.py) | how many answers judged in T switch into a third language (not only English) | `results/switch_check.json` |
| [`sensitivity.py`](sensitivity.py) | success over the layer × α dev grid, every model, MGSM and LCB | `results/sensitivity.json` |
| [`agreement.py`](agreement.py) | whether a method gets the same items right as the native question (Cohen's κ) | `../mgsm/results/<model>/agreement.json` |
