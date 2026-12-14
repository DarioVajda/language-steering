# The Language Confusion Benchmark

The cross-lingual part of the Language Confusion Benchmark (LCB; Marchisio et al., 2024): English prompts that ask for
a reply in another language ("Write in Japanese."). It scores only the language of a short reply (100 new tokens), so
it measures steering's effect on the language without its cost to reasoning.

## Setup

* **Data**: the three cross-lingual sources (okapi, sharegpt, complex_prompts), about 300 prompts per language. A
  hash of (source, row) puts a third of the prompts in dev and the rest in test, the same prompts in every language.
* **Languages**: a 14-language pilot of the instruction alone on dev (`--pilot`) picked those where it fails most:
  ja, zh, ru, hi and ar, plus tr as a control where it works.
* **Steering**: the vector from English to T, at one layer, on the prompt only (POLS) or also on the generated tokens.
  The layer and α are chosen on dev, per language and as one setting shared by all languages.
* **Measures**: LCB's line-level pass rate (LPR), ported from its `compute_metrics.py`; also the word-level pass
  rate, the share of English replies and of degenerate replies.
* **Tests**: exact McNemar tests per language against the instruction, Holm over the languages.

## Results

LPR on test (%), mean over the six languages: the instruction reaches 90.4, 87.3, 92.6 and 15.7 (Llama-3.1-8B, Qwen3-8B,
Qwen3-32B, Gemma-3-12B), POLS 95.6, 95.9, 95.6 and 94.9, and ReCoVeR 98.5, 96.8, 98.0 and 97.8. The per-language table
is in the paper's appendix (`paper_lcb.py`).

## Running it

```bash
bash experiments/lcb/run.sh <model> <gpus> <workers per gpu>   # pilot, dev grid, selection, test, tables
bash experiments/lcb/recover.sh <model> ...                     # ReCoVeR (after run.sh)
LCB_MODEL=<model> python -m experiments.lcb.ablation           # the ablation (after ../mgsm/every_layer.sh)
```

## Files

| File | Contents | Output (`results/<model>/`) |
| --- | --- | --- |
| [`data.py`](data.py) | the LCB prompts and the dev/test split | |
| [`generate.py`](generate.py) | generation of every condition, with steering | `generations/` |
| [`analyse.py`](analyse.py) | the LCB metrics, the selection, the tests | `summary.json`, `summary_prompt.json`, `summary_pilot.json` |
| [`recover.py`](recover.py), [`recover.sh`](recover.sh) | ReCoVeR (and the every-layer arms, with `LCB_ARM`) | `summary_recover.json`, `summary_every_steer*.json` |
| [`lape.py`](lape.py) | LAPE (run by [`../lape/run.sh`](../lape/run.sh)) | `summary_lape.json` |
| [`ablation.py`](ablation.py) | one layer or every layer, the prompt only or every token | `summary_ablation.json` |
| [`paper_lcb.py`](paper_lcb.py) | the paper's per-language table | `paper/figures/` |
