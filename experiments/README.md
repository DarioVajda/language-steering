# Experiments

Every number, table and figure of the paper comes from a script in this folder. Run everything from the repository
root, as modules (`python -m experiments.<folder>.<script>`), after `pip install -e .` and `python -m pols.data`.

## Conventions

* **The model** is chosen with an environment variable, a key of `pols.model.MODELS`: `XL_MODEL` for MGSM, MMLU-ProX and
  the analyses, `LCB_MODEL` for LCB (`llama-3.1-8b`, `qwen3-8b`, `qwen3-32b` or `gemma3-12b`).
* **The `.sh` scripts** run one stage of the study on one machine. They use every GPU they can see (one worker per GPU,
  or several where they say so), then write the tables. On a Slurm cluster, submit one with
  `sbatch --gres gpu:<n> --wrap "bash experiments/<folder>/<script>.sh ..."`. Each script's header gives its arguments.
  The scripts set `HF_HUB_OFFLINE=1`, so download the models first (`hf download <model id>`).
* **Workers share the work through claim files**: each takes the next free unit (one arm on one language pair, say)
  by creating a file under `generations/claims/<job id>/`. A unit's output does not depend on which worker ran it, so
  more jobs can join a running one as helpers (the `[main job id]` argument), and a stopped run resumes where it was.
* **Outputs**: each script writes to `<folder>/results/<model>/`. The per-item generations (`generations/`, about 35 GB
  in all) are not in the repository. The JSON summaries computed from them are, and every table can be rebuilt from
  those summaries.
* **The paper's tables**: the `paper_*.py` scripts write LaTeX into `paper/figures/` (the paper's source, not part of
  this repository). The other figures were typed in from the JSON summaries named in the table below.

## From the paper to the scripts

| Paper | What | Script | Output (`results/<model>/`) |
| --- | --- | --- | --- |
| Table 1, MGSM | instruction, POLS and the other steering arms, native | [`mgsm/run.sh`](mgsm/run.sh) ([`generate.py`](mgsm/generate.py), [`analyse.py`](mgsm/analyse.py)) | `summary.json` |
| Table 1, MGSM | best prompt (four instruction variants) | [`mgsm/generate.py`](mgsm/generate.py) `prompts`, [`mgsm/prompt_variants.py`](mgsm/prompt_variants.py) | `prompt_variants.json` |
| Table 1, MGSM | ReCoVeR | [`mgsm/recover.sh`](mgsm/recover.sh) ([`recover.py`](mgsm/recover.py)) | `recover.json` |
| Table 1, all | LAPE (neurons, then MGSM, LCB and MMLU-ProX) | [`lape/run.sh`](lape/run.sh) | `lape.json`, `lape/results/<model>/neurons.json` |
| Table 1, MGSM | the baselines with prefill | [`mgsm/baselines_prefill.sh`](mgsm/baselines_prefill.sh) | `baselines_prefill.json` |
| Table 1, MMLU-ProX | every method, STEM and HSS | [`mmlu_prox/pilot.sh`](mmlu_prox/pilot.sh), [`models.sh`](mmlu_prox/models.sh) ([`pilot.py`](mmlu_prox/pilot.py)) | `pilot_4096_from2048[_boxed]_all.json` |
| Table 1, LCB | the instruction and steering, ReCoVeR | [`lcb/run.sh`](lcb/run.sh), [`lcb/recover.sh`](lcb/recover.sh) | `summary*.json` |
| Table 1, App. B | paired tests, failing pairs, confidence intervals | [`mgsm/main_tests.py`](mgsm/main_tests.py), [`native_tests.py`](mgsm/native_tests.py), [`robustness.py`](mgsm/robustness.py), [`mmlu_prox/tests.py`](mmlu_prox/tests.py) | `main_tests.json`, ... |
| Fig. 2 | the strength trade-off of ReCoVeR and POLS (dev) | [`mgsm/strength_tradeoff.py`](mgsm/strength_tradeoff.py) | `mgsm/results/strength_tradeoff.json` |
| Table 2, App. A | ablation: every layer and every position | [`mgsm/every_layer.sh`](mgsm/every_layer.sh), [`mgsm/ablation.py`](mgsm/ablation.py), [`lcb/ablation.py`](lcb/ablation.py) | `ablation.json`, `summary_ablation.json` |
| App. A.2 | steering the last prompt token only | [`mgsm/last_token.sh`](mgsm/last_token.sh) | `last_token.json` |
| Sec. 5.1, App. F | teacher-forced divergence from the native answer | [`analysis/kl.sh`](analysis/kl.sh), [`analyse_kl.py`](analysis/analyse_kl.py) | `kl.json` |
| Fig. 3, App. G | forcing the first answer tokens in T or S | [`analysis/prefill.sh`](analysis/prefill.sh), [`paper_forced_start.py`](analysis/paper_forced_start.py) | `prefill.json` |
| Fig. 4, App. H | the logit lens on the last prompt position | [`analysis/logit_lens.py`](analysis/logit_lens.py), [`logit_lens_top5.py`](analysis/logit_lens_top5.py) | `logit_lens*.json` |
| Fig. 5 | how many FLORES sentences the vector needs | [`analysis/flores_subsets.sh`](analysis/flores_subsets.sh) | `flores_subsets.json` |
| App. C | per-pair winner map and per-language table | [`mgsm/paper_per_pair.py`](mgsm/paper_per_pair.py) | (LaTeX) |
| App. D.5 | LLM-judge validation of the scoring | [`validation/`](validation/README.md) | `validation/results/summary.json` |
| App. D.6 | layer and strength sensitivity | [`mgsm/paper_layer_sensitivity.py`](mgsm/paper_layer_sensitivity.py), [`checks/sensitivity.py`](checks/sensitivity.py) | (LaTeX), `checks/results/sensitivity.json` |
| App. E | LCB per language | [`lcb/paper_lcb.py`](lcb/paper_lcb.py) | (LaTeX) |
| App. I | generation speed | [`mgsm/speed.sh`](mgsm/speed.sh) | `speed.json` |

## The order of the runs

1. `mgsm/run.sh <model> <gpus> <workers per gpu>`: the steering vectors, the dev grid over layer × α on the 11 tuning
   pairs, the selection, then every arm on the 99 held-out pairs. The same for `lcb/run.sh`.
2. The baselines, which reuse the selection and the vectors: `mgsm/recover.sh` and `lcb/recover.sh`, `lape/run.sh`,
   `mgsm/baselines_prefill.sh`.
3. MMLU-ProX (`mmlu_prox/pilot.sh` for Llama-3.1-8B, free-form; `mmlu_prox/models.sh` for the others, boxed). It uses
   the layer and α chosen on MGSM.
4. The ablations, the analyses and the tests, in any order.

## Folders

| Folder | Contents |
| --- | --- |
| [`mgsm/`](mgsm/README.md) | the main experiment (110 language pairs × 200 test items), its baselines, ablations and tests |
| [`mmlu_prox/`](mmlu_prox/README.md) | MMLU-ProX: the same methods on STEM and humanities and social sciences |
| [`lcb/`](lcb/README.md) | the Language Confusion Benchmark (short answers, language only) |
| [`lape/`](lape/README.md) | the LAPE neuron identification (`pols.lape`) and its runs on every benchmark |
| [`analysis/`](analysis/README.md) | Section 5: where the answer's language is decided |
| [`validation/`](validation/README.md) | the LLM-judge audit of the language check and the answer parser |
| [`checks/`](checks/README.md) | checks of the implementation (ReCoVeR and LAPE against the authors' code) and of claims in the appendix |
| [`LOG.md`](LOG.md) | the history of the study, including the experiments that are not in the paper |
