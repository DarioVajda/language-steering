# Experiment log

One row per study (a group of runs that answers one question), in the order they were run, including the studies
that led nowhere. The studies marked *archived* are not on `main`: their code, results and full write-ups are on the
[`research-history`](https://github.com/DarioVajda/language-steering/tree/research-history) branch, a copy of the
repository as it was before it was cleaned up for release.

## Index

All dates are 2026. Llama is Llama-3.1-8B-Instruct. Success is an answer that is correct and in the target language T.

| Dates | Question | Result | Decision | Where |
| --- | --- | --- | --- | --- |
| Oct 22 | Does a sentence-level representation split into a mean, a meaning and a language part (the proposal's hypotheses 1 and 2)? | Yes at the sentence level: the language subspace holds 45% of the variance at layer 16 and 77% at layer 31, against 0.2% for a random subspace | keep the language vector | *archived*: [`pca_analysis/`](https://github.com/DarioVajda/language-steering/tree/research-history/src/experiments/pca_analysis) |
| Oct 22 | Does it also hold per token, so that each token needs its own steering strength? | No: in the middle layers only about 7% of a word's change under translation lies in the language directions, and a per-token scale removes 1–2% beyond a constant shift | pivot to one constant vector per language pair | *archived*: [`word_level_analysis/`](https://github.com/DarioVajda/language-steering/tree/research-history/src/experiments/word_level_analysis) |
| Oct 22 – Nov 4 | Does steering the in-context examples toward the query's language help multilingual ICL (Kirtane and Huang, 2026)? XNLI, MGSM, MSVAMP | XNLI +2.1 points, but a wrong-language vector recovers 80% of it; no effect on maths (MGSM 71.1 vs 71.2); English examples already match target-language ones | drop ICL; the gain is not specific to the language | *archived*: [`icl/`](https://github.com/DarioVajda/language-steering/tree/research-history/src/icl) |
| Nov 4 | Was the maths evaluation fair? | No: a 512-token cap cut off long answers unevenly across languages | rerun at 2048 tokens with a locale-aware parser; every later study uses this | (the parser is now `langsteer.mgsm.parse`) |
| Nov 5 | Can steering make the model answer in a language other than the question's (MKQA)? | It switches the language reliably, but "Answer in T." is already in T 97–100% of the time and keeps more answers correct | find a setting where the instruction fails | *archived*: [`output_language/`](https://github.com/DarioVajda/language-steering/tree/research-history/src/experiments/output_language) |
| Nov 6 – Dec 11 | Short answers: the Language Confusion Benchmark (cross-lingual part) | The instruction alone reaches 87–93% for three of the four models (Gemma: 16%); steering lifts all four to about 95% or more | keep as the language-only benchmark of Table 1 | [`langsteer.lcb`](../src/langsteer/lcb) |
| Nov 12 | English question, answer wanted in T, on MGSM | The instruction is in T 99% of the time; prompt-only steering adds 1.6 points (77.0 → 78.6), steering alone loses accuracy | the source language must vary too | *archived*: [`mgsm_steering/`](https://github.com/DarioVajda/language-steering/tree/research-history/src/experiments/mgsm_steering) |
| Nov 12 – Dec 11 | All 110 source → target pairs of MGSM, four models: instruction vs steering, all-token vs prompt-only | The instruction fails often (Llama 34.0% success); instruction + prompt-only steering at one layer (POLS) is best or near it for every model | **the main experiment** | [`langsteer.mgsm`](../src/langsteer/mgsm) |
| Nov 13 – 16 | How does steering change the answer? Teacher forcing, forced start, logit lens | The language is decided in the last layers and largely by the first answer token | Section 5 | [`langsteer.analysis`](../src/langsteer/analysis) |
| Nov 17 | How many FLORES sentences does the vector need? | As few as 3 keep most of the gain | Section 5.3 | [`langsteer.analysis`](../src/langsteer/analysis) |
| Nov 18 | ReCoVeR, as published (all layers, all tokens, norm restore), with only α tuned on dev | Best on LCB, but it loses accuracy on long chains of thought (Llama MGSM accuracy 67.3 → 57.9%) | baseline of Table 1 | [`langsteer.mgsm`](../src/langsteer/mgsm), [`langsteer.lcb`](../src/langsteer/lcb) |
| Nov 22 – 28 | What makes the difference between ReCoVeR and POLS: one layer or the prompt only? | Steering only the prompt keeps the accuracy; one layer is enough | Table 2 | [`langsteer.mgsm`](../src/langsteer/mgsm) |
| Nov 22 – Dec 11 | A second reasoning benchmark that is not maths: MMLU-ProX (replaces MSVAMP, machine-translated) | The same ranking as MGSM; Llama is scored free-form, because it often omits a requested `\boxed{}` | Table 1 | [`langsteer.mmlu_prox`](../src/langsteer/mmlu_prox) |
| Nov 28 | Is POLS slower? | No: Llama decodes at the same speed as with the instruction alone (90.8 vs 90.6 tokens/s at batch 1; ReCoVeR 80.1, LAPE 82.7) | App. I | [`langsteer.mgsm`](../src/langsteer/mgsm) |
| Dec 6 | LAPE language neurons (CLaS-Bench's intervention) | Strong on MGSM for Qwen3-32B, but it loses up to 21.5 points on MMLU-ProX | baseline of Table 1 | [`lape`](../src/lape) |
| Dec 6 – 11 | Prefilling the answer in T, alone and with each steering method | A strong baseline that steering still improves (Llama MGSM 53.7 → 64.9% with POLS) | Table 1 | [`langsteer.mgsm`](../src/langsteer/mgsm) |
| Dec 11 | Steering only the last prompt token | Worse in all four models: fewer answers stay in T | App. A.2 | [`langsteer.mgsm`](../src/langsteer/mgsm) |
| Dec 14 | Do our language check and answer parser agree with an LLM judge (gpt-oss-120b)? | The language check never accepts what the judge rejects; the parser undercounts Llama's MMLU-ProX accuracy by up to ~4 points for all methods alike | App. D.5 | [`langsteer.validation`](../src/langsteer/validation) |

## What the dead ends taught

* **Measure success, not the language alone.** The early studies (MKQA, English → T on MGSM) measured how often the
  answer was in T, and there the instruction was already near 100%. The problem only appears when the question's
  language varies, and the cost of steering only appears when the answer has to be correct as well.
* **Controls first.** On XNLI, a wrong-language vector did almost as well as the right one, so the gain was not
  language steering. Every steering result since has random-direction and wrong-target controls
  (`instruction_steer_prompt_random`, `instruction_steer_prompt_wrong` in [`langsteer.mgsm.steering`](../src/langsteer/mgsm/steering.py)).
* **One vector per language pair.** The word-level analysis found no per-token structure worth a token-dependent
  strength, which led to the simple method: one difference of means, one layer, the prompt only.
