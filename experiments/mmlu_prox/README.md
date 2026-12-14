# MMLU-ProX: reasoning outside maths

The same question as on MGSM, on MMLU-ProX (Xuan et al., 2025): the question and its ten options are in S, with
zero-shot chain of thought, and the answer is wanted in T. The layer and α of every steering method come from MGSM
dev and are not retuned.

## Setup

* **Subsets**: 200 STEM questions (physics, chemistry, engineering, biology and computer science, 40 each; maths is
  left out, to stay away from MGSM) and 200 humanities and social sciences (HSS: law, economics, psychology, business,
  health, philosophy, history and *other*, 25 each). The same questions are used in all 11 languages.
* **Prompt**: the question, the options lettered A, B, ..., then "Let's think step by step." written in S, as
  MMLU-ProX writes it. Qwen3 and Gemma are also asked, in S, to end with `\boxed{X}`.
* **Decoding**: greedy in two stages. Up to 2048 new tokens, then every capped answer is continued to 4096, the capped
  answers of all pairs pooled into full batches. An answer still capped counts as wrong.
* **Scoring**: Llama-3.1-8B is scored free-form, because it often drops a requested box. Its letter comes from a box,
  an answer cue ("the answer is" and its translations) or an option's text. The other models are scored by their last
  `\boxed{X}`. The language is judged by `pols.judge` with the LaTeX maths removed.
* **Tests** ([`tests.py`](tests.py)): as on MGSM, McNemar per held-out pair with Holm, and bootstrap CIs.

## Results

Mean success over the 99 held-out pairs (%): STEM / HSS.

| | Llama-3.1-8B | Qwen3-8B | Qwen3-32B | Gemma-3-12B |
| --- | ---: | ---: | ---: | ---: |
| Native question (ceiling) | 28.7 / 23.2 | 55.9 / 40.5 | 70.1 / 56.0 | 51.2 / 47.1 |
| Instruction | 9.9 / 8.7 | 3.2 / 3.1 | 49.8 / 37.6 | 46.1 / 42.0 |
| ReCoVeR | 19.2 / 16.4 | 38.7 / 28.1 | 63.3 / 49.7 | **49.2** / **44.6** |
| LAPE | 18.7 / 16.3 | 40.8 / 28.7 | 48.3 / 38.7 | 45.3 / 41.7 |
| **POLS** | **22.9** / **19.8** | **45.7** / **32.8** | **64.4** / **50.6** | 47.3 / 44.0 |

## Running it

```bash
bash experiments/mmlu_prox/pilot.sh llama-3.1-8b "" --max-new 4096 --first-cap 2048 --pairs all   # Llama, free-form
bash experiments/mmlu_prox/models.sh                     # Qwen3-8B, Gemma-3-12B and Qwen3-32B, boxed, one after another
XL_MODEL=<model> python -m experiments.mmlu_prox.tests [--format boxed] --max-new 4096 --first-cap 2048
bash experiments/mmlu_prox/boxed_pilot.sh                # the answer-format pilot (first 3 questions per category)
```

The baselines' MMLU-ProX runs are started by [`../lape/run.sh`](../lape/run.sh) and
[`../mgsm/baselines_prefill.sh`](../mgsm/baselines_prefill.sh).

## Files

| File | Contents |
| --- | --- |
| [`pilot.py`](pilot.py) | data, prompts, every arm, the two-stage decoding, scoring and the tables (`run`, `analyse`) |
| [`pilot.sh`](pilot.sh), [`models.sh`](models.sh), [`boxed_pilot.sh`](boxed_pilot.sh) | the runs, one worker per GPU |
| [`tests.py`](tests.py) | paired tests and confidence intervals |
| `results/<model>/pilot_4096_from2048[_boxed]_all.json` | every number of the paper; `_tests.json`: the tests; `_first3.json`: the format pilot |
