# MGSM: the main experiment

The question is in a source language S and the answer is wanted in a target language T. An answer counts only if it
is correct **and** in T (*success*, scored by `pols.judge`). There are 110 ordered pairs of the 11 MGSM languages
(English included, as any other language), 200 test items each, and four models.

## Setup

* **Split**: the 250 MGSM items are sorted by `crc32(id)`; the first 50 are dev, the other 200 test (`pols.mgsm.split`).
* **Tuning pairs**: 11 pairs, drawn with a fixed seed before any generation, so that every language is the source of
  one pair and the target of one: en→sw, bn→ru, de→te, es→de, fr→en, ja→zh, ru→es, sw→ja, te→th, th→bn, zh→fr. The
  layer and α of every steering arm are chosen on their dev items, and the other 99 pairs are held out.
* **Decoding**: greedy, at most 2048 new tokens. Qwen3's thinking is off.
* **Arms** (all in [`generate.py`](generate.py)):
  * `source`, `native`: the question in S, resp. in T (the reference and the ceiling).
  * `instruction`: the question in S + "Answer in T." written in S. There are also variants with the instruction
    in English, in T, as a system message, or before the question; the best one on dev is the *best prompt*.
  * `instruction_steer_prompt`: the instruction + the vector on the prompt only, at one layer. **This is POLS.**
  * `steer`, `steer_prompt`, `instruction_steer`: without the instruction, and/or with the generated tokens steered
    too.
  * Controls: a random direction of the same norm, and the vector towards a wrong language.
  * `instruction_prefill`, `instruction_steer_prompt_prefill`: the answer starts with "Let's think step by step."
    in T, and only the continuation is judged.
* **Tests**: exact McNemar tests on paired items, Holm-corrected over the 99 held-out pairs. Confidence intervals come
  from 2000 bootstrap resamples of the test items.

## Results

Mean test success over the 99 held-out pairs (%), from `results/<model>/summary.json` and the baselines' summaries:

| | Llama-3.1-8B | Qwen3-8B | Qwen3-32B | Gemma-3-12B |
| --- | ---: | ---: | ---: | ---: |
| Native question (ceiling) | 72.3 | 76.3 | 83.5 | 82.8 |
| Instruction | 34.0 | 41.2 | 69.4 | 72.9 |
| **POLS** (instruction + prompt-only steering) | **63.4** | **71.1** | **80.0** | **77.7** |
| ReCoVeR | 56.7 | 66.1 | 79.6 | 77.2 |
| Control: random direction | 32.2 | 40.2 | 69.3 | 51.7 |
| Control: vector towards a wrong language | 16.2 | 30.1 | 69.8 | 65.4 |
| Held-out pairs below 30%: instruction / POLS | 47 / 2 | 42 / 5 | 13 / 1 | 4 / 0 |

POLS is significantly better than the instruction in 57, 62, 31 and 11 held-out pairs (Holm), and significantly worse
in 0, 0, 4 and 1.

## Running it

```bash
bash experiments/mgsm/run.sh <model> <gpus> <workers per gpu>    # vectors, dev grid, selection, test, tables
XL_MODEL=<model> python -m experiments.mgsm.generate prompts     # the prompt variants (after run.sh), then:
XL_MODEL=<model> python -m experiments.mgsm.prompt_variants --arms instruction_target,instruction_prefill,instruction_steer_prompt_prefill
bash experiments/mgsm/recover.sh --main <model> ...               # ReCoVeR: dev grid over α, selection, test
bash experiments/mgsm/baselines_prefill.sh --main <model> ...     # ReCoVeR and LAPE with the prefill (MGSM and MMLU-ProX)
bash experiments/mgsm/every_layer.sh <model> ...                  # the every-layer cells of the ablation (MGSM and LCB)
bash experiments/mgsm/last_token.sh <model> ...                   # steering the last prompt token only
bash experiments/mgsm/speed.sh                                    # generation speed, all models on one GPU
```

The analyses run on the CPU from the stored generations, e.g. `XL_MODEL=<model> python -m experiments.mgsm.main_tests`.

## Files

| File | Contents | Output (`results/<model>/`) |
| --- | --- | --- |
| [`generate.py`](generate.py) | pairs, tuning pairs, arms, prompts, vectors and the work units (stages `vectors`, `dev`, `test`, `prompts`) | `generations/` |
| [`run.sh`](run.sh) | every stage in one job, optionally shared with helper jobs | |
| [`analyse.py`](analyse.py) | the dev selection, the tests against the instruction, the tables | `summary.json`, `generations/chosen.json` |
| [`prompt_variants.py`](prompt_variants.py) | the instruction variants and the prefill against the instruction | `prompt_variants.json` |
| [`recover.py`](recover.py), [`recover.sh`](recover.sh) | the ReCoVeR baseline (also the every-layer arms, with `XL_ARM`) | `recover.json`, `every_steer*.json` |
| [`lape.py`](lape.py) | the LAPE baseline (run by [`../lape/run.sh`](../lape/run.sh)) | `lape.json` |
| [`baselines_prefill.py`](baselines_prefill.py), [`.sh`](baselines_prefill.sh) | ReCoVeR and LAPE with the prefill | `baselines_prefill.json` |
| [`main_tests.py`](main_tests.py) | paired tests between the methods of the main table, and the failing pairs | `main_tests.json` |
| [`native_tests.py`](native_tests.py) | tests against the native question, and bootstrap CIs of the means | `native_tests.json` |
| [`robustness.py`](robustness.py) | the held-out pairs with success below 10% and 30% | `robustness.json` |
| [`ablation.py`](ablation.py), [`every_layer.sh`](every_layer.sh) | one layer or every layer, the prompt only or every token | `ablation.json` |
| [`last_token.py`](last_token.py), [`.sh`](last_token.sh) | steering the last prompt token only | `last_token.json` |
| [`strength_tradeoff.py`](strength_tradeoff.py) | the dev trade-off between steering strength, language and accuracy (Fig. 2) | `../strength_tradeoff.json` |
| [`speed.py`](speed.py), [`speed.sh`](speed.sh) | decoding speed of every method, batch 1, 16 and 128 | `speed.json` |
| [`paper_per_pair.py`](paper_per_pair.py), [`paper_layer_sensitivity.py`](paper_layer_sensitivity.py) | the paper's per-pair figure and table, and its sensitivity figure | `paper/figures/` |
