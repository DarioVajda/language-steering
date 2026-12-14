# Validation: is the scoring right?

An audit of the two automatic decisions behind every number: the language check (`pols.judge`, fastText) and the
MMLU-ProX answer parser (`experiments/mmlu_prox/pilot.py`). An LLM judge, gpt-oss-120b, re-labels random samples,
without being told the languages involved or our decisions.

| Step | Script | Output |
| --- | --- | --- |
| 1. Draw the samples: 340 MGSM responses of the main table's methods (the hardest targets oversampled), and 100 of Llama-3.1-8B on MMLU-ProX, stratified by how the parser read the letter | [`sample.py`](sample.py) | `results/sample_*.jsonl`, `results/parser_routes.json` |
| 2. Label them with the judge (one GPU node; resumable) | [`judge.py`](judge.py) | `results/judge_*.jsonl` |
| 3. Compare: agreement, Cohen's κ, and the change of success or accuracy if the judge were right, with bootstrap CIs | [`analyse.py`](analyse.py) | `results/summary.json` |
| 4. The paper's table | [`paper_table.py`](paper_table.py) | `paper/figures/validation_table.tex` |

**Findings** (Appendix D.5). The language check never accepts a response the judge rejects. It rejects some correct
ones, mostly in Swahili, so success is slightly underestimated for all methods alike. The parser almost always agrees
with the judge when it reads a letter, but misses a few correct answers it cannot read, so Llama-3.1-8B's MMLU-ProX
accuracy is undercounted by up to about 4 points, again for all methods alike.

The samples and labels (`*.jsonl`) are not in the repository; `sample.py` draws the same samples again (fixed seed).
