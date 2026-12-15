"""The LAPE intervention of CLaS-Bench (Gurgurov et al., 2026; 3-lape_generate.py, function factory_llama /
factory_gemma2, reimplemented) as an intervention of langsteer.model.Model.generate.

In every MLP, at every position (the prompt with its chat template, and every generated token), on act(gate) before
the product with up:
  - with deactivation, the neurons of the source language S are set to 0 (index_fill_ with deactivation_strength 0;
    without it, --no_deactivation, they are left alone);
  - then the neurons of the target language T get, with strength 1, "additive": += avg(T), "replacement": = avg(T),
    avg(T) = average_activations[layer, neuron, T] cast to the activation's dtype (bf16).
Per row this is act' = act * keep + add (keep 0 on the deactivated neurons, and for replacement on T's; add avg(T) on
T's, 0 elsewhere), with the same bf16 rounding as the in-place operations (lape.check: bit-identical MLP outputs).
Llama, Qwen3 and Gemma 3 compute their MLP as down_proj(act_fn(gate_proj(x)) * up_proj(x)), each block with its own
act_fn module, which the hooks are on.

    Neurons(Lape.load(model, method, deactivate, ratio), pairs)   # pairs[i] = (S, T) of row i
"""
import functools

import torch

from lape.identify import LANGS, averages_path, load_activations, masks_path


class Lape:
    """One configuration of the intervention: called with pairs [(S, T)], it returns (keep, add)
    [layers, len(pairs), inter] (bf16, on the GPU) with act' = act * keep[l, k] + add[l, k] for a row of pair k."""

    def __init__(self, masks, avg, method, deactivate):
        """masks[lang][layer] and avg [layers, inter, langs] float32, the languages in the order of LANGS."""
        assert method in ("additive", "replacement"), method
        self.masks, self.avg, self.method, self.deactivate = masks, avg, method, deactivate
        assert len(self.masks) == len(LANGS) == self.avg.size(-1)

    @classmethod
    def load(cls, model, method, deactivate, ratio):
        """The configuration from the neurons of model (a key of langsteer.models.MODELS; lape.identify)."""
        masks = torch.load(masks_path(model, ratio))
        if not averages_path(model, ratio).exists():
            return cls(masks, load_activations(model)[2], method, deactivate)
        a = torch.load(averages_path(model, ratio))  # only the entries the intervention reads; the rest stay 0
        avg = torch.zeros(len(masks[0]), a["inter"], len(LANGS))
        for k, per_layer in enumerate(a["values"]):
            for l, v in enumerate(per_layer):
                avg[l, masks[k][l], k] = v
        return cls(masks, avg, method, deactivate)

    @classmethod
    def chosen(cls, model, chosen):
        """The configuration of a chosen.json ({method, deactivate, ratio})."""
        return cls.load(model, chosen["method"], chosen["deactivate"], chosen["ratio"])

    def __call__(self, pairs):
        L, I, _ = self.avg.shape
        keep = torch.ones(L, len(pairs), I, dtype=torch.bfloat16)
        add = torch.zeros(L, len(pairs), I, dtype=torch.bfloat16)
        for k, (s, t) in enumerate(pairs):
            ti = LANGS.index(t)
            for l in range(L):
                act = self.masks[ti][l]
                if self.deactivate:
                    keep[l, k, self.masks[LANGS.index(s)][l]] = 0
                if self.method == "replacement":
                    keep[l, k, act] = 0
                add[l, k, act] = self.avg[l, act, ti].to(torch.bfloat16)
        return keep.cuda(), add.cuda()


class Neurons:
    """The intervention of configuration lape on rows whose (S, T) pairs are pairs."""

    def __init__(self, lape, pairs):
        self.pairs = sorted(set(pairs))
        self.index = [self.pairs.index(p) for p in pairs]
        self.keep, self.add = lape(self.pairs)

    def rows(self, b):
        """[B]: the index of each row's pair."""
        return torch.tensor([self.index[i] for i in b], device="cuda")

    def hooks(self, model, st, span):
        keep, add = self.keep, self.add

        def hook(j, mod, args, o):
            k = st["vec"]
            return o * keep[j].index_select(0, k)[:, None] + add[j].index_select(0, k)[:, None]

        return [b.mlp.act_fn.register_forward_hook(functools.partial(hook, j)) for j, b in enumerate(model.blocks)]
