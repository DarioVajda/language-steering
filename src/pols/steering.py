"""POLS, prompt-only language steering: the instruction "Answer in <T>." plus the language vector on the prompt.

The vector from source language S to target T at layer l is v = mu_T(l) - mu_S(l) (pols.vectors). It is added,
times alpha, to the output of block l at every prompt position from the start of the user message to the end of the
prompt (the assistant header included); the generated tokens are not steered (pols.hooks.Steer). The prompt is the
question in S followed by the instruction written in S (langsteer.languages.INSTRUCTION).

    from pols import POLS
    pols = POLS("llama-3.1-8b")
    pols(["Janet's ducks lay 16 eggs per day. ..."], src="en", tgt="sw")   # -> [answer in Swahili]
"""
from langsteer.languages import INSTRUCTION
from langsteer.model import Model
from pols.hooks import Steer
from pols.vectors import language_means

# (layer, alpha) chosen on the MGSM dev items of the 11 tuning pairs (langsteer.mgsm.steering; generations/chosen.json)
SETTINGS = {"llama-3.1-8b": (16, 1), "qwen3-8b": (28, 1), "qwen3-32b": (40, 1), "gemma3-12b": (24, 1)}


class POLS:
    """A model (a key of langsteer.models.MODELS) with its chosen setting; call it on questions to get the answers."""

    def __init__(self, name="llama-3.1-8b", layer=None, alpha=None):
        self.model = Model(name)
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
        hook = Steer(self.layer, [self.vector(src, tgt)] * len(texts)) if steer else None
        return [r[0] for r in self.model.generate(texts, hook)]
