# Analysis: where the answer's language is decided (Section 5)

All on MGSM, from the main run's generations and vectors (run [`../mgsm/run.sh`](../mgsm/run.sh) first). The outputs
go next to the MGSM results, in `../mgsm/results/<model>/`.

| Script | Question | Output |
| --- | --- | --- |
| [`kl.py`](kl.py), [`kl.sh`](kl.sh), [`analyse_kl.py`](analyse_kl.py) | With the native answer fed in (teacher forcing), how far is each method's next-token distribution from the native question's, by position in the answer? | `kl.json` |
| [`prefill.py`](prefill.py), [`prefill.sh`](prefill.sh) | If the first k tokens of the answer are forced in T (or in S), does the rest follow? | `prefill.json` |
| [`paper_forced_start.py`](paper_forced_start.py) | the paper's forced-start table | `paper/figures/` |
| [`logit_lens.py`](logit_lens.py), [`logit_lens_top5.py`](logit_lens_top5.py) | At which layer does the last prompt position start to predict a first token in T? (top 5: each language scored by its 5 most common first tokens, the paper's Fig. 4) | `logit_lens.json`, `logit_lens_top5.json` |
| [`flores_subsets.py`](flores_subsets.py), [`flores_subsets.sh`](flores_subsets.sh) | How many FLORES sentences does the vector need (1, 3, 10, 100, three draws each)? | `flores_subsets.json` |

Findings: the language of the answer is decided in the last layers, and largely by its first tokens. Forcing a start
in T carries most answers into T, which makes prefill a strong baseline. A vector from 3 FLORES sentences keeps most
of POLS's gain.

```bash
bash experiments/analysis/kl.sh <model> <gpus> && XL_MODEL=<model> python -m experiments.analysis.analyse_kl
bash experiments/analysis/prefill.sh <model> <gpus>
for m in logit_lens logit_lens_top5; do XL_MODEL=<model> python -m experiments.analysis.$m run && XL_MODEL=<model> python -m experiments.analysis.$m analyse; done
bash experiments/analysis/flores_subsets.sh <model>:<workers per gpu> ...
```
