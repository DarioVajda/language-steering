<h1 align="center">Steering the Output Language of LLMs without Sacrificing Reasoning Capabilities</h1>

<p align="center">
  <a href="website/static/language-steering.pdf"><img src="https://img.shields.io/badge/Paper-PDF-b31b1b" alt="Paper (PDF)"></a>
  <a href="https://dariovajda.github.io/language-steering/"><img src="https://img.shields.io/badge/Project-Page-5b2a86" alt="Project Page"></a>
  <a href="https://huggingface.co/datasets/DarioVajda/language-steering-eval"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-language--steering--eval-yellow" alt="Evaluation data on Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue" alt="License: MIT"></a>
</p>

<p align="center">
  <strong>Dario Vajda</strong>
</p>

<p align="center">
  University of Cambridge
</p>

---

![POLS on a real example: a Spanish question, the answer wanted in English](website/static/images/main_figure.png)

## Abstract

LLMs often fail to answer in the requested language when it differs from the question's, and activation steering is a
common fix. Yet steering is judged by output language, not by the model's reasoning. We evaluate steering on
multilingual reasoning (MGSM, MMLU-ProX) across four models and 110 language pairs, counting an answer only if it is
correct and in the requested language. Existing methods trade reasoning for language: ReCoVeR leads a language-only
benchmark, yet on Llama-3.1-8B its MGSM accuracy falls from 67.3% to 57.9%, and LAPE loses up to 21.5 points on
MMLU-ProX. We propose **Prompt-Only Language Steering (POLS)**, which applies ReCoVeR's direction at one layer, to the
prompt only, from as few as three translated sentences, and keeps accuracy within 2.6 points of the instruction. We
find the answer's language is decided in the final layers and strongly biased by its first token. Accordingly,
prefilling the answer in the requested language is a strong baseline, but usually does not saturate performance.
Steering complements it: adding POLS improves the prefill significantly in 8 of 12 settings (Llama-3.1-8B MGSM: 53.7%
to 64.9%; ReCoVeR: 57.6%, LAPE: 62.5%), and with prefill POLS matches or outperforms every other method on every
reasoning benchmark.

---

## 🧭 The method in one paragraph

The prompt is the question in language S followed by the instruction *"Answer in T."*, written in S. POLS adds the
**language vector** v = μ<sub>T</sub> − μ<sub>S</sub> to the output of **one** decoder layer, at **the prompt tokens
only**. μ<sub>L</sub> is the mean hidden state of the 997 FLORES-200 dev sentences in L. The generated tokens are never
steered, so the model's reasoning runs on unmodified states, and the only cost is one vector addition during the
prompt pass.

---

## 📊 Results

**Success** is the share of answers that are both correct and in the requested language T (%), as a mean over the 99
held-out language pairs of MGSM. The layer of each model was chosen on 11 separate tuning pairs.

| Method | Llama-3.1-8B | Qwen3-8B | Qwen3-32B | Gemma-3-12B |
| --- | ---: | ---: | ---: | ---: |
| Instruction ("Answer in T.") | 34.0 | 41.2 | 69.4 | 72.9 |
| Best prompt | 48.4 | 45.1 | 72.9 | 75.1 |
| ReCoVeR | 56.7 | 66.1 | 79.6 | 77.2 |
| LAPE | 61.3 | 67.1 | **81.9** | 76.5 |
| **POLS** | **63.4** | **71.1** | 80.0 | **77.7** |
| *with the answer prefilled in T:* | | | | |
| Instruction | 53.7 | 72.6 | 79.7 | 79.8 |
| ReCoVeR | 57.6 | 73.3 | 81.9 | 78.6 |
| LAPE | 62.5 | 68.6 | **82.2** | 79.5 |
| **POLS** | **64.9** | **74.0** | **82.2** | **80.0** |
| *Native question (ceiling)* | *72.3* | *76.3* | *83.5* | *82.8* |

Bold: the best in each block. Without prefill, POLS is also the best or second-best method on both halves of
MMLU-ProX (STEM and HSS) for every model. The full results, with the Language Confusion
Benchmark and the separate accuracy and language rates, are in the paper (Table 1) and in
[`experiments/`](experiments/README.md).

---

## 🛠️ Installation

Recommended environment: **Python 3.10, PyTorch 2.14.1+cu130 and transformers 5.20.1**.

```bash
pip install -r requirements.txt && pip install -e .
python -m langsteer.data     # MGSM, MMLU-ProX, LCB, FLORES-200 and the fastText language identifier -> data/raw_data/
```

---

## 🚀 Quick start

Ask Llama-3.1-8B-Instruct the Spanish question of the figure above and get the answer in English:

```python
from pols import POLS

pols = POLS("llama-3.1-8b")  # Llama-3.1-8B-Instruct, steered at layer 16 (also: qwen3-8b, qwen3-32b, gemma3-12b)
question = "Jimmy tiene $2 más que el doble de dinero que tiene Ethel. Si Ethel tiene $8, ¿cuánto dinero tiene Jimmy?"
print(pols([question], src="es", tgt="en")[0])               # instruction + POLS: "To find out how much money ..."
print(pols([question], src="es", tgt="en", steer=False)[0])  # the instruction alone: "Primero, debemos ..."
```

The first call computes the two language means from FLORES-200 (a few seconds on one GPU). Any of the 11 MGSM
languages can be the source or the target: `en bn de es fr ja ru sw te th zh`. The method's pieces (the vectors and
the steering hook) are in [`src/pols/`](src/pols), and the two baselines in [`src/recover/`](src/recover) (ReCoVeR) and
[`src/lape/`](src/lape) (LAPE); each is an intervention of `langsteer.model.Model.generate`, which takes any of them.

---

## 🔁 Reproducing the paper

Every table and figure comes from the experiment harness in [`src/langsteer/`](src/langsteer), run by the scripts in
[`experiments/`](experiments/README.md), whose README maps each table and figure to its command. The generations
(about 35 GB) are not in the repository, but the summaries every table is computed from are, in
`experiments/results/`, together with the settings chosen on MGSM dev, the language vectors and the LAPE neurons, so
a rerun skips the tuning. The evaluation data is on
[Hugging Face](https://huggingface.co/datasets/DarioVajda/language-steering-eval). For example, the MGSM study of one
model on a node with 4 GPUs:

```bash
GPUS=4 bash experiments/mgsm.sh llama-3.1-8b   # test runs with the shipped settings, baselines, tests
```

The study's history, including the experiments that did not make it into the paper, is in
[`experiments/LOG.md`](experiments/LOG.md).

```
src/
  pols/              POLS: the language vectors and the steering hook
  recover/           the ReCoVeR baseline
  lape/              the LAPE baseline: neuron identification and intervention
  langsteer/         the experiments: generation, scoring, statistics, the task engine, and one subpackage per
                     benchmark (mgsm, lcb, mmlu_prox), the analyses and the LLM-judge audit
experiments/
  *.sh               one script per benchmark or group of studies, and slurm.sh to submit one
  results/           the summaries of every run: mgsm, lcb, mmlu_prox, lape, checks, validation
website/             the project page
```

---

## 📖 Citation

```bibtex
@misc{vajda2026steering,
  title={Steering the Output Language of {LLMs} without Sacrificing Reasoning Capabilities},
  author={Dario Vajda},
  year={2026},
  url={https://github.com/DarioVajda/language-steering},
}
```

---

## 📄 License

The code is released under the [MIT License](LICENSE). The benchmarks, FLORES-200, the fastText model and the language
models keep their own licenses.
