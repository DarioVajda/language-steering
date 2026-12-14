"""POLS, prompt-only language steering: the instruction "Answer in <T>." plus the language vector on the prompt.

The vector from source language S to target T at layer l is v = mu_T(l) - mu_S(l), mu_L(l) the mean output of
decoder block l over the tokens of the 997 FLORES-200 dev sentences in L (the first token of each, the attention sink,
excluded). It is added, times alpha, to the output of block l at every prompt position from the start of the user
message to the end of the prompt (the assistant header included); the generated tokens are not steered. The prompt
is the question in S followed by the instruction written in S (pols.languages.INSTRUCTION).

    from pols import POLS
    pols = POLS("llama-3.1-8b")
    pols(["Janet's ducks lay 16 eggs per day. ..."], src="en", tgt="sw")   # -> [answer in Swahili]
"""
from pols.languages import INSTRUCTION, flores
from pols.model import MODELS, Model

# (layer, alpha) chosen on the MGSM dev items of the 11 tuning pairs (experiments/mgsm, generations/chosen.json)
SETTINGS = {"llama-3.1-8b": (16, 1), "qwen3-8b": (28, 1), "qwen3-32b": (40, 1), "gemma3-12b": (24, 1)}


def language_means(model, langs):
    """{lang: [n_layers + 1, d]}: the mean hidden state of each language's FLORES-200 dev sentences, at every
    layer (index l: the output of block l; 0: the embeddings)."""
    return {L: model.mean_states(flores(L)) for L in langs}


class POLS:
    """A model (a key of pols.model.MODELS) with its chosen setting; call it on questions to get the answers."""

    def __init__(self, name="llama-3.1-8b", layer=None, alpha=None):
        self.model = Model(MODELS[name]["hf"])
        self.layer, self.alpha = SETTINGS.get(name, (None, 1))
        self.layer, self.alpha = layer or self.layer, alpha or self.alpha
        assert self.layer, f"no chosen layer for {name}: pass layer="
        self.means = {}

    def vector(self, src, tgt):
        for L in (src, tgt):
            if L not in self.means:
                self.means[L] = language_means(self.model, [L])[L][self.layer]
        return self.alpha * (self.means[tgt] - self.means[src])

    def __call__(self, questions, src, tgt, steer=True):
        """The greedy answers to questions (in src) with the instruction to answer in tgt; steer=False gives the
        instruction alone (the baseline)."""
        texts = [f"{q}\n\n{INSTRUCTION[src][tgt]}" for q in questions]
        v = [self.vector(src, tgt)] * len(texts) if steer else None
        return [r[0] for r in self.model.generate(texts, self.layer if steer else None, v, prompt_only=True)]
