"""ReCoVeR's training-free steering (Sterz et al., 2025; the "naive" arithmetic of recover/steering.py in
github.com/hSterz/recover @ 4c6eb4d, reimplemented) as an intervention of langsteer.model.Model.generate.

Recover(vecs, alpha): vecs[i] is [n_layers + 1, d], the difference r_T - r_S of the mean hidden states of row i's
target and source languages (index 0: the embeddings; recover.vectors), and every block j adds
alpha * vecs[i][j] / |vecs[i][j]| to its output at every position but the first token of the prompt, and at every
generated token unless prompt_only. With restore_norm (on in all their published runs), each output is then rescaled
to the norm of the block's unsteered output, at every position. The arithmetic follows naive_steer operation by
operation: the vector in float32, (h + v) in float32 cast back to h's dtype, then out / |out| * |h| in that dtype
(recover.check compares it with their code).
"""
import functools

import torch


class Recover:
    def __init__(self, vecs, alpha, restore_norm=True, prompt_only=False):
        self.vecs, self.alpha, self.restore_norm, self.prompt_only = vecs, alpha, restore_norm, prompt_only

    def rows(self, b):
        """[B, n_layers + 1, d]: alpha times the unit vectors of rows b, float32 as in ReCoVeR."""
        v = torch.stack([self.vecs[i] for i in b]).to("cuda", torch.float32)
        return v / torch.linalg.norm(v, dim=-1, keepdim=True) * self.alpha

    def hooks(self, model, st, span):
        """Forward hooks on every block: the first steered position of each row in the prefill is the one after its
        first token (span.first), the end of its prompt span.stop."""
        start, stop, prompt_only, restore_norm = span.first, span.stop, self.prompt_only, self.restore_norm

        def hook(j, mod, args, o):
            h = o[0] if isinstance(o, tuple) else o
            v = st["vec"][:, j + 1, None]  # the output of block j + 1 (1-indexed) <- hidden state index j + 1
            if h.shape[1] > 1:  # prefill
                p = torch.arange(h.shape[1], device="cuda")[None]
                on = (p >= start) & (p < stop) if prompt_only else p >= start
                out = (h + on[..., None] * v).to(h.dtype)
            elif not prompt_only:  # decoding step
                out = (h + v).to(h.dtype)
            else:
                return o
            if restore_norm:
                out = out / torch.linalg.norm(out, dim=-1, keepdim=True) * torch.linalg.norm(h, dim=-1, keepdim=True)
            return (out, *o[1:]) if isinstance(o, tuple) else out

        return [b.register_forward_hook(functools.partial(hook, j)) for j, b in enumerate(model.blocks)]
