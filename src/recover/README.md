# ReCoVeR (baseline)

ReCoVeR's training-free language steering (Sterz et al., 2025), reimplemented from the "naive" arithmetic of
[hSterz/recover](https://github.com/hSterz/recover) @ 4c6eb4d as an intervention of `langsteer.model.Model.generate`.
Every block j adds α · u(j) to its output, u(j) the unit vector of μ<sub>T</sub>(j) − μ<sub>S</sub>(j), at every
position but the prompt's first token and at every generated token, then rescales the output to its unsteered norm.

| Module | Contents |
| --- | --- |
| [`vectors.py`](vectors.py) | the mean hidden states of FLORES-200 per language, at every layer, and the vector of a pair |
| [`hooks.py`](hooks.py) | `Recover(vecs, alpha, restore_norm=True, prompt_only=False)`: the intervention |
| [`check.py`](check.py) | the hooks against the authors' code (identical logits), batched decoding, their vector collection, and their LCB setting; needs a clone of their repository |

```python
from langsteer.model import Model
from recover.hooks import Recover
from recover.vectors import means, vector

M = Model("llama-3.1-8b")
mu = means(M, ["de", "ja"])
answers = M.generate(texts, Recover([vector(mu, "de", "ja")] * len(texts), alpha=1))
```
