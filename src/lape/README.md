# LAPE (baseline)

Language-specific neurons (Tang et al., 2024) with the identification and the intervention of CLaS-Bench (Gurgurov et
al., 2026; [d-gurgurov/CLaS-Bench](https://github.com/d-gurgurov/CLaS-Bench) @ 72ca457), reimplemented on Hugging Face
models. The neurons are identified once per model over 14 languages from 10 M Wikipedia tokens each; the intervention
sets S's neurons to 0 (optionally) and T's to, or shifted by, their mean activation in T, in every MLP at every
position.

| Module | Contents |
| --- | --- |
| [`identify.py`](identify.py) | the corpus, the recording of the MLP activations, the identification, CLaS-Bench's 12 configurations; `python -m langsteer.run lape.identify work` |
| [`hooks.py`](hooks.py) | `Lape` (one configuration's tables) and `Neurons` (the intervention on rows with their (S, T) pairs) |
| [`check.py`](check.py) | the recording, the MLP outputs and generation against CLaS-Bench's own code (bit-identical); needs a clone of it |

```python
from langsteer.model import Model
from lape.hooks import Lape, Neurons

M = Model("llama-3.1-8b")
lape = Lape.load("llama-3.1-8b", "additive", True, 5)   # method, deactivate S, neuron ratio (%)
answers = M.generate(texts, Neurons(lape, [("de", "ja")] * len(texts)))
```
