# LAPE: language-specific neurons

The LAPE baseline (Tang et al., 2024) with the identification and the intervention of CLaS-Bench (Gurgurov et al.,
2026), reimplemented on Hugging Face models in [`pols.lape`](../../src/pols/lape.py) and checked against the authors'
code by [`../checks/lape_check.py`](../checks/lape_check.py).

* **Neurons**: for each of 14 languages (the 11 MGSM languages and LCB's hi, tr and ar), the MLP activations over
  10 M tokens of Wikipedia. The neurons with the lowest entropy of activation probability over the languages are kept
  (1, 3 or 5% of all neurons) and assigned to the languages where they are active.
* **Intervention**: at every position, S's neurons are set to 0 (optionally) and T's are set to, or shifted by, their
  mean activation in T. CLaS-Bench's 12 configurations are tuned on dev for each benchmark.

```bash
python -m pols.data wikipedia                 # the corpus (~4 GB)
bash experiments/lape/run.sh --main <model> ...   # neurons, then MGSM, LCB and MMLU-ProX, one worker per GPU
```

`results/<model>/neurons.json` counts the neurons per language and layer (`python -m pols.lape summary <model>`). The
recordings and masks are not in the repository. The results on each benchmark are in
`../mgsm/results/<model>/lape.json`, `../lcb/results/<model>/summary_lape.json` and the MMLU-ProX summaries.
