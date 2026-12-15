"""The steering of POLS as an intervention of langsteer.model.Model.generate: a vector added to the output of one
decoder block (or several), on the prompt only or also on the generated tokens.

Steer(layer, vecs) adds vecs[i] to the output of block layer (1-indexed) for row i, at every position from the
start of its user message: up to the end of the prompt with prompt_only (POLS; the assistant header is part of the
prompt, a forced start of the answer is not), and at every generated token too without it. With a tuple of layers,
vecs[i] is [len(layers), d] and block layers[k] adds vecs[i][k], with the same positions. With last_only (and
prompt_only), the vector is added at the last prompt position only: the last token of the assistant header, the
position the first answer token is predicted from. The vectors are added in bf16, the dtype of the hidden states.
"""
import functools

import torch


class Steer:
    def __init__(self, layer, vecs, prompt_only=True, last_only=False):
        assert not last_only or prompt_only, "last_only steers a prompt position"
        self.layer, self.vecs, self.prompt_only, self.last_only = layer, vecs, prompt_only, last_only

    def rows(self, b):
        """[B, 1 or len(layers), d]: the vectors of rows b, bf16."""
        v = torch.stack([self.vecs[i] for i in b]).to("cuda", torch.bfloat16)
        return v if isinstance(self.layer, tuple) else v[:, None]

    def hooks(self, model, st, span):
        start = span.stop - 1 if self.last_only else span.start
        stop, prompt_only = span.stop, self.prompt_only

        def hook(k, mod, args, o):
            h = o[0] if isinstance(o, tuple) else o
            v = st["vec"][:, k:k + 1]
            if h.shape[1] > 1:  # prefill
                p = torch.arange(h.shape[1], device="cuda")[None]
                on = (p >= start) & (p < stop) if prompt_only else p >= start
                h = h + on[..., None].to(h.dtype) * v
            elif not prompt_only:  # decoding step
                h = h + v
            return (h, *o[1:]) if isinstance(o, tuple) else h

        layers = self.layer if isinstance(self.layer, tuple) else (self.layer,)
        return [model.blocks[l - 1].register_forward_hook(functools.partial(hook, k)) for k, l in enumerate(layers)]
