# POLS: prompt-only language steering

The question in S, followed by the instruction "Answer in T." written in S, with the language vector
v = μ<sub>T</sub> − μ<sub>S</sub> added to the output of one decoder layer at the prompt tokens only (from the start
of the user message to the end of the prompt). μ<sub>L</sub> is the mean hidden state of the 997 FLORES-200 dev
sentences in L, without each sentence's first token. The generated tokens are not steered.

| Module | Contents |
| --- | --- |
| [`steering.py`](steering.py) | `POLS`: a model with the layer and α chosen in the paper (`SETTINGS`); call it on questions |
| [`vectors.py`](vectors.py) | the language means and the vector of a pair |
| [`hooks.py`](hooks.py) | `Steer`: the vector added to one block's output (or several blocks'), on the prompt only or on every token, as an intervention of `langsteer.model.Model.generate` |
| [`check.py`](check.py) | the several-layer path of `Steer`, given one layer, generates exactly what the one-layer path did |

```python
from pols import POLS

pols = POLS("llama-3.1-8b")                                   # layer 16, alpha 1
pols(["Janet's ducks lay 16 eggs per day. ..."], src="en", tgt="sw")   # -> [the answer in Swahili]
```

Lower level, with any vector, layer and model of `langsteer.models.MODELS`:

```python
from langsteer.model import Model
from pols.hooks import Steer
from pols.vectors import language_means, vector

M = Model("qwen3-8b")
mu = language_means(M, ["de", "ja"])
answers = M.generate(texts, Steer(28, [vector(mu, 28, "de", "ja")] * len(texts)))   # [(text, n_tokens, capped)]
```
