# Experiments

Every number, table and figure of the paper comes from the code in [`src/langsteer`](../src/langsteer), the harness of
the experiments, with the three methods in [`src/pols`](../src/pols), [`src/recover`](../src/recover) (ReCoVeR) and
[`src/lape`](../src/lape) (LAPE). This folder holds the scripts that run it and the results. Run everything from the
repository root, after `pip install -e .` and `python -m langsteer.data` (the benchmarks, FLORES-200 and the fastText
language identifier).

## Running

* **One entry point**: `python -m langsteer.run [--models M ...] [--gpus N] <module> [arguments]` runs a study (e.g.
  `mgsm.steering work`) for the models given (default: the four of the paper), with one worker process per GPU. The
  model is a key of `langsteer.models.MODELS`: `llama-3.1-8b`, `qwen3-8b`, `qwen3-32b` or `gemma3-12b`.
* **Studies resume**: a study is a list of stages of tasks (`langsteer.pipeline`), each task one output file, skipped
  if the file exists. Workers share the tasks through claim files under `generations/claims/`, and a task's output does
  not depend on which worker ran it, so a stopped run resumes where it was, and more GPUs can join a running study
  from another machine (the same command with `--helper`). An analysis task is skipped like any other once its output
  exists: after adding arms or runs, rerun the analysis itself (e.g. `mmlu_prox.experiment analyse`).
* **The scripts** in this folder run the studies in order, one line per study: `mgsm.sh`, `lape.sh`, `lcb.sh`,
  `mmlu_prox.sh`, `ablation.sh`, `analysis.sh` and `validation.sh`. Each takes the models as arguments
  and the number of GPUs in `GPUS`, e.g. `GPUS=4 bash experiments/mgsm.sh llama-3.1-8b`. On a Slurm cluster,
  `bash experiments/slurm.sh <gpus> [sbatch options --] <script> [models]` submits one as a job on one node.
* **Models** are loaded from the Hugging Face cache; download them first (`hf download <model id>`).
* **Outputs**: `results/<benchmark>/<model>/`. The per-item generations (`generations/`, about 35 GB in all) are not in
  the repository; the JSON summaries computed from them are, and every table can be rebuilt from those.
* **Shipped settings**: the repository keeps what MGSM dev chose and what is costly to recompute, so a rerun goes
  straight to the test runs: per model, in `results/mgsm/<model>/generations/`, the language vectors (`vectors.pt`,
  `recover/vectors.pt`), the chosen settings (`chosen*.json`, `*/chosen.json`, with the dev grids in
  `*/dev_grid.json`), and in `results/lape/<model>/masks/` the LAPE neurons with the average activations their
  intervention adds. A study skips its dev grid while its
  choice exists; delete the `chosen*.json` files to tune again, or `masks/` to identify the neurons again. MMLU-ProX
  reuses these settings; LCB tunes its own on its dev split. Rebuilding `mgsm.steering`'s summary needs the dev
  generations, since it reports the dev grid from them.
* **The evaluation data** (the MGSM, MMLU-ProX and LCB items with their dev/test splits, and the language pairs) is on
  Hugging Face: [`DarioVajda/language-steering-eval`](https://huggingface.co/datasets/DarioVajda/language-steering-eval).
  The code builds the same items from the original datasets (`python -m langsteer.data`).
* **The paper's tables and figures** were made from the JSON summaries named below.

The order: `mgsm.sh` (it chooses the layer and α every other benchmark reuses), `lape.sh` (the LAPE neurons, before the
LAPE runs of `mgsm.sh`, `lcb.sh` and `mmlu_prox.sh`), `lcb.sh`, `mmlu_prox.sh`, then the ablations, analyses and
validation in any order.

## From the paper to the code

Outputs are in `results/<benchmark>/<model>/` unless shown otherwise.

| Paper | What | Command (`langsteer.*`) | Output |
| --- | --- | --- | --- |
| Table 1, MGSM | instruction, POLS and the other steering arms, native | `mgsm.steering work` | `mgsm/<model>/summary.json` |
| Table 1, MGSM | best prompt (four instruction variants) and the prefill | `mgsm.prompt_variants work` | `prompt_variants.json` |
| Table 1, MGSM | ReCoVeR, LAPE | `mgsm.baselines work --method recover\|lape` | `recover.json`, `lape.json` |
| Table 1, MGSM | the baselines with the prefill | `mgsm.baselines_prefill work` | `baselines_prefill.json` |
| Table 1, MMLU-ProX | every method, STEM and HSS | `mmlu_prox.experiment work`, `analyse` | `mmlu_prox/<model>/pilot_4096_from2048[_boxed]_all.json` |
| Table 1, LCB | the instruction and our steering; ReCoVeR, LAPE | `lcb.steering work`; `lcb.baselines work --method ...` | `lcb/<model>/summary*.json` |
| Table 1, App. B | paired tests, failing pairs, confidence intervals | `mgsm.main_tests`, `mgsm.native_tests`, `mgsm.robustness`, `mmlu_prox.tests` | `main_tests.json`, ... |
| Fig. 2 | the strength trade-off of ReCoVeR and POLS (dev) | `mgsm.strength_tradeoff` | `mgsm/strength_tradeoff.json` |
| Table 2, App. A | ablation: every layer and every position | `{mgsm,lcb}.baselines work --method every_steer[_prompt]`, `mgsm.ablation`, `lcb.ablation` | `ablation.json`, `summary_ablation.json` |
| App. A.2 | steering the last prompt token only | `mgsm.last_token work` | `last_token.json` |
| Sec. 5.1, App. F | teacher-forced divergence from the native answer | `analysis.kl work`, `analysis.analyse_kl` | `kl.json` |
| Fig. 3, App. G | forcing the first answer tokens in T or S | `analysis.forced_start work`, `paper.forced_start` | `prefill.json` |
| Fig. 4, App. H | the logit lens on the last prompt position | `analysis.logit_lens work`, `analysis.logit_lens_top5 work` | `logit_lens*.json` |
| Fig. 5 | how many FLORES sentences the vector needs | `analysis.flores_subsets work` | `flores_subsets.json` |
| App. C | per-pair winner map and per-language table | `paper.per_pair` | (LaTeX) |
| App. D.5 | LLM-judge validation of the scoring | `validation.sample`, `validation.judge`, `validation.analyse`, `paper.validation` | `validation/summary.json` |
| App. D.6 | layer and strength sensitivity | `paper.layer_sensitivity`, `analysis.sensitivity` | (LaTeX), `checks/sensitivity.json` |
| App. E | LCB per language | `paper.lcb` | (LaTeX) |
| App. I | generation speed | `mgsm.speed` | `speed.json` |

Each module's docstring describes the study in full: its arms, data, selection, measures and outputs.

## MGSM: the main experiment

The question is in a source language S and the answer is wanted in a target language T. An answer counts only if it
is correct **and** in T (*success*, scored by `langsteer.judge`). There are 110 ordered pairs of the 11 MGSM languages
(English included, as any other language), 200 test items each, and four models.

* **Split**: the 250 MGSM items are sorted by `crc32(id)`; the first 50 are dev, the other 200 test
  (`langsteer.mgsm.split`).
* **Tuning pairs**: 11 pairs, drawn with a fixed seed before any generation, so that every language is the source of
  one pair and the target of one: en→sw, bn→ru, de→te, es→de, fr→en, ja→zh, ru→es, sw→ja, te→th, th→bn, zh→fr. The
  layer and α of every steering arm are chosen on their dev items, and the other 99 pairs are held out.
* **Decoding**: greedy, at most 2048 new tokens. Qwen3's thinking is off.
* **Arms** (`langsteer.mgsm.steering`):
  * `source`, `native`: the question in S, resp. in T (the reference and the ceiling).
  * `instruction`: the question in S + "Answer in T." written in S. There are also variants with the instruction
    in English, in T, as a system message, or before the question; the best one on dev is the *best prompt*.
  * `instruction_steer_prompt`: the instruction + the vector on the prompt only, at one layer. **This is POLS.**
  * `steer`, `steer_prompt`, `instruction_steer`: without the instruction, and/or with the generated tokens steered
    too.
  * Controls: a random direction of the same norm, and the vector towards a wrong language.
  * `instruction_prefill`, `instruction_steer_prompt_prefill`: the answer starts with "Let's think step by step."
    in T, and only the continuation is judged.
* **Baselines** (`langsteer.mgsm.baselines`): ReCoVeR as published (every block, every token, norm restore; α tuned on
  dev) and LAPE (CLaS-Bench's 12 configurations, tuned on dev).
* **Tests**: exact McNemar tests on paired items, Holm-corrected over the 99 held-out pairs. Confidence intervals come
  from 2000 bootstrap resamples of the test items.

Mean test success over the 99 held-out pairs (%):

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

## MMLU-ProX: reasoning outside maths

The same question on MMLU-ProX (Xuan et al., 2025): the question and its ten options are in S, with zero-shot chain of
thought, and the answer is wanted in T. The layer and α of every steering method come from MGSM dev and are not
retuned (`langsteer.mmlu_prox.experiment`).

* **Subsets**: 200 STEM questions (physics, chemistry, engineering, biology and computer science, 40 each; maths is
  left out, to stay away from MGSM) and 200 humanities and social sciences (HSS: law, economics, psychology, business,
  health, philosophy, history and *other*, 25 each). The same questions are used in all 11 languages.
* **Prompt**: the question, the options lettered A, B, ..., then "Let's think step by step." written in S, as
  MMLU-ProX writes it. Qwen3 and Gemma are also asked, in S, to end with `\boxed{X}`.
* **Decoding**: greedy in two stages. Up to 2048 new tokens, then every capped answer is continued to 4096, the capped
  answers of all pairs pooled into full batches. An answer still capped counts as wrong.
* **Scoring**: Llama-3.1-8B is scored free-form, because it often drops a requested box. Its letter comes from a box,
  an answer cue ("the answer is" and its translations) or an option's text. The other models are scored by their last
  `\boxed{X}`. The language is judged by `langsteer.judge` with the LaTeX maths removed.
* **Tests** (`langsteer.mmlu_prox.tests`): as on MGSM, McNemar per held-out pair with Holm, and bootstrap CIs.

Mean success over the 99 held-out pairs (%), STEM / HSS:

| | Llama-3.1-8B | Qwen3-8B | Qwen3-32B | Gemma-3-12B |
| --- | ---: | ---: | ---: | ---: |
| Native question (ceiling) | 28.7 / 23.2 | 55.9 / 40.5 | 70.1 / 56.0 | 51.2 / 47.1 |
| Instruction | 9.9 / 8.7 | 3.2 / 3.1 | 49.8 / 37.6 | 46.1 / 42.0 |
| ReCoVeR | 19.2 / 16.4 | 38.7 / 28.1 | 63.3 / 49.7 | **49.2** / **44.6** |
| LAPE | 18.7 / 16.3 | 40.8 / 28.7 | 48.3 / 38.7 | 45.3 / 41.7 |
| **POLS** | **22.9** / **19.8** | **45.7** / **32.8** | **64.4** / **50.6** | 47.3 / 44.0 |

The answer-format pilot (`--first 3 --format boxed`, the first three questions of each category) is in
`pilot_4096_from2048_boxed_first3.json`.

## The Language Confusion Benchmark

The cross-lingual part of LCB (Marchisio et al., 2024): English prompts that ask for a reply in another language
("Write in Japanese."). It scores only the language of a short reply (100 new tokens), so it measures steering's
effect on the language without its cost to reasoning (`langsteer.lcb`).

* **Data**: the three cross-lingual sources (okapi, sharegpt, complex_prompts), about 300 prompts per language. A
  hash of (source, row) puts a third of the prompts in dev and the rest in test, the same prompts in every language.
* **Languages**: a 14-language pilot of the instruction alone on dev picked those where it fails most: ja, zh, ru, hi
  and ar, plus tr as a control where it works.
* **Steering**: the vector from English to T, at one layer, on the prompt only (POLS) or also on the generated tokens.
  The layer and α are chosen on dev, per language and as one setting shared by all languages.
* **Measures**: LCB's line-level pass rate (LPR), ported from its `compute_metrics.py`; also the word-level pass
  rate, the share of English replies and of degenerate replies.
* **Tests**: exact McNemar tests per language against the instruction, Holm over the languages.

LPR on test (%), mean over the six languages: the instruction reaches 90.4, 87.3, 92.6 and 15.7 (Llama-3.1-8B,
Qwen3-8B, Qwen3-32B, Gemma-3-12B), POLS 95.6, 95.9, 95.6 and 94.9, and ReCoVeR 98.5, 96.8, 98.0 and 97.8. The
per-language table is in the paper's appendix.

## LAPE: language-specific neurons

The LAPE baseline (Tang et al., 2024) with the identification and the intervention of CLaS-Bench (Gurgurov et al.,
2026), reimplemented on Hugging Face models in [`src/lape`](../src/lape).

* **Neurons**: for each of 14 languages (the 11 MGSM languages and LCB's hi, tr and ar), the MLP activations over
  10 M tokens of Wikipedia. The neurons with the lowest entropy of activation probability over the languages are kept
  (1, 3 or 5% of all neurons) and assigned to the languages where they are active.
* **Intervention**: at every position, S's neurons are set to 0 (optionally) and T's are set to, or shifted by, their
  mean activation in T. CLaS-Bench's 12 configurations are tuned on dev for each benchmark.

`results/lape/<model>/neurons.json` counts the neurons per language and layer. The recordings and masks are not in the
repository.

## Analyses: where the answer's language is decided (Section 5)

All on MGSM, from the main run's generations and vectors (`langsteer.analysis`); the outputs go to
`results/mgsm/<model>/`.

| Module | Question | Output |
| --- | --- | --- |
| `kl`, `analyse_kl` | With the native answer fed in (teacher forcing), how far is each method's next-token distribution from the native question's, by position in the answer? | `kl.json` |
| `forced_start` | If the first k tokens of the answer are forced in T (or in S), does the rest follow? | `prefill.json` |
| `logit_lens`, `logit_lens_top5` | At which layer does the last prompt position start to predict a first token in T? (top 5: each language scored by its 5 most common first tokens, the paper's Fig. 4) | `logit_lens.json`, `logit_lens_top5.json` |
| `flores_subsets` | How many FLORES sentences does the vector need (1, 3, 10, 100, three draws each)? | `flores_subsets.json` |
| `agreement` | Does a method get the same items right as the native question (Cohen's κ)? | `agreement.json` |

The language of the answer is decided in the last layers, and largely by its first tokens. Forcing a start in T
carries most answers into T, which makes prefill a strong baseline. A vector from 3 FLORES sentences keeps most of
POLS's gain.

## Validation: is the scoring right?

An audit of the two automatic decisions behind every number (`langsteer.validation`): the language check
(`langsteer.judge`, fastText) and the MMLU-ProX answer parser (`langsteer.mmlu_prox.letter`). An LLM judge,
gpt-oss-120b, re-labels random samples, without being told the languages involved or our decisions.

1. `sample`: 340 MGSM responses of the main table's methods (the hardest targets oversampled), and 100 of Llama-3.1-8B
   on MMLU-ProX, stratified by how the parser read the letter.
2. `judge`: the judge's labels (one GPU node; resumable).
3. `analyse`: agreement, Cohen's κ, and the change of success or accuracy if the judge were right, with bootstrap
   CIs -> `results/validation/summary.json`.

The language check never accepts a response the judge rejects. It rejects some correct ones, mostly in Swahili, so
success is slightly underestimated for all methods alike. The parser almost always agrees with the judge when it reads
a letter, but misses a few correct answers it cannot read, so Llama-3.1-8B's MMLU-ProX accuracy is undercounted by up
to about 4 points, again for all methods alike. The samples and labels (`*.jsonl`) are not in the repository;
`sample` draws the same samples again (fixed seed).

## Checks

Checks of the implementation and of claims in the appendix; none is needed to reproduce the tables.

| Module | What it checks | Output |
| --- | --- | --- |
| `recover.check` | our ReCoVeR matches the authors' code (hooks, vectors, their LCB numbers); needs a clone of `hSterz/recover` | `mgsm/<model>/recover_check_*.json` |
| `lape.check` | our LAPE gives bit-identical MLP outputs to CLaS-Bench's code; needs a clone of it | printed |
| `pols.check` | the several-layer path of the steering hook, given one layer, generates exactly what the one-layer path did | printed |
| `langsteer.analysis.check_instructions` | the 100 non-English instructions, back-translated with NLLB-200 and labelled by fastText | `checks/instructions.json` |
| `langsteer.analysis.switch_check` | how many answers judged in T switch into a third language (not only English) | `checks/switch_check.json` |
| `langsteer.analysis.sensitivity` | success over the layer × α dev grid, every model, MGSM and LCB | `checks/sensitivity.json` |

## The code

```
src/langsteer/
  run.py, pipeline.py    the entry point and the task engine (stages, tasks, claims)
  model.py, models.py    batched greedy generation with an intervention; the four models
  languages.py, data.py  the languages, FLORES-200 and the prompt texts; the downloads
  judge.py, stats.py     the language check and correctness; McNemar, Holm, bootstrap, kappa
  mgsm/                  MGSM: data and prompts, our steering, prompt variants, baselines, tests, ablations, speed
  lcb/                   LCB: data and scoring, our steering, baselines, ablation
  mmlu_prox/             MMLU-ProX: data, prompts and parsing, the experiment, tests
  analysis/              Section 5 and the appendix checks
  validation/            the LLM-judge audit
src/pols/, src/recover/, src/lape/   the three methods: vectors (or neurons), hooks, checks
```

The history of the study, including the experiments that did not make it into the paper, is in [`LOG.md`](LOG.md).
