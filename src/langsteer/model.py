"""The model wrapper: batched greedy chat generation, with an optional intervention on the forward pass.

Model.generate decodes greedily, batch by batch, and lets an intervention change the forward pass: the steering of
POLS (pols.hooks.Steer), ReCoVeR (recover.hooks.Recover) or LAPE (lape.hooks.Neurons). An intervention has two
methods:
  rows(b)                    its per-row state for the rows b of a batch (a tensor whose first dimension is the row),
                             e.g. each row's steering vector; the rows that finish leave the batch, and their state
                             with them
  hooks(model, state, span)  registers its forward hooks and returns their handles; state["vec"] is the per-row
                             state of the rows still generating, span the positions of the batch's prompts (Span)
Model.mean_states gives the mean hidden state of a set of texts at every layer, from which the language vectors are
built (pols.vectors).

Layer indexing: layer l (1..n_layers) is the output of decoder block l, and layer 0 the embedding output, as in the
hidden_states of Hugging Face models.
"""
from dataclasses import dataclass

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer

from langsteer import attention  # noqa: F401  (registers the "sdpa_gqa_decode" attention)
from langsteer.models import MODELS

MAX_NEW, MAX_BATCH = 2048, 128  # the defaults: new tokens per answer, rows per batch


@dataclass
class Span:
    """Positions in a left-padded prefill batch, each [B, 1]: start, the first token of the user message; first, the
    position after the row's first token; stop, the end of the prompt (where a forced start of the answer begins)."""
    start: torch.Tensor
    first: torch.Tensor
    stop: torch.Tensor


def chat(tok, texts, system=None):
    """The chat prompts (generation prompt included) of user messages texts, with system messages system[i] if
    given. Qwen3's thinking is off (enable_thinking=False; the other templates ignore it). Gemma 3's template has
    no system role: it puts the system message at the start of the user turn."""
    system = system or [None] * len(texts)
    return [tok.apply_chat_template(([{"role": "system", "content": s}] if s else [])
                                    + [{"role": "user", "content": t}],
                                    tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for t, s in zip(texts, system)]


class Model:
    def __init__(self, name):
        """name: a key of MODELS or a Hugging Face id."""
        name = MODELS[name]["hf"] if name in MODELS else name
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.pad_token, self.tok.padding_side = self.tok.eos_token, "left"
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()
        self.model.set_attn_implementation("sdpa_gqa_decode")
        self.decoder = self.model.get_decoder()  # the text decoder (Gemma 3 wraps it in an image-text model)
        self.blocks = self.decoder.layers
        eos = self.model.generation_config.eos_token_id
        self.eos = torch.tensor(eos if isinstance(eos, list) else [eos], device="cuda")

    @torch.inference_mode()
    def mean_states(self, texts, bs=50):
        """[n_layers + 1, d]: mean over tokens of each layer's output, then over texts. The first token is
        excluded: it is the attention sink, with a norm 50-100x that of the others (Llama's BOS; Qwen3, which adds
        no BOS, uses the first word of the text)."""
        acc = torch.zeros(len(self.blocks) + 1, self.model.config.get_text_config().hidden_size, device="cuda")
        for i in range(0, len(texts), bs):
            b = self.tok(texts[i:i + bs], return_tensors="pt", padding=True).to("cuda")
            pos = (b.attention_mask.cumsum(1) - 1).clamp(min=0)
            hs = self.model(**b, position_ids=pos, output_hidden_states=True).hidden_states
            m = b.attention_mask.clone()
            m[torch.arange(m.shape[0]), m.argmax(1)] = 0  # the first real token (the sink)
            m = m.unsqueeze(-1).float()
            for l, h in enumerate(hs):
                acc[l] += ((h.float() * m).sum(1) / m.sum(1)).sum(0)
        return acc / len(texts)

    @torch.inference_mode()
    def generate(self, texts, steer=None, system=None, prefix=None, return_ids=False, max_new=MAX_NEW,
                 max_batch=MAX_BATCH):
        """Greedy chat responses [(text, n_tokens, capped)]. texts[i] is the user message, system[i] (if given) a
        system message before it, steer an intervention (see the module docstring) or None.
        With prefix (token ids per row, possibly empty), row i's answer starts with prefix[i] (forced; part of
        the answer) and the model continues it, within max_new answer tokens in all; then each result is (answer,
        n_tokens, capped, continuation), the answer being prefix + continuation and n_tokens counting the
        continuation. With return_ids, each result ends with the generated token ids (the continuation's).
        The rows are sorted by prompt length and decoded in batches of at most max_batch, so a row's answer does
        not depend on the other texts of the call beyond its batch."""
        tok = self.tok
        ps = chat(tok, texts, system)
        forced, prefix = prefix is not None, prefix or [[] for _ in texts]
        ids = [tok(p, add_special_tokens=False).input_ids + f for p, f in zip(ps, prefix)]
        pre = [len(tok(p[:p.index(t)], add_special_tokens=False).input_ids) for p, t in zip(ps, texts)]
        order = sorted(range(len(texts)), key=lambda i: (len(ids[i]), i))
        out = [None] * len(texts)
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            for s in range(0, len(order), max_batch):
                b = order[s:s + max_batch]
                v = steer.rows(b) if steer else None
                for i, (row, k, d) in zip(b, self._batch([ids[i] for i in b], [pre[i] for i in b],
                                                       [len(prefix[i]) for i in b], steer, v, max_new)):
                    text = tok.decode(prefix[i] + row[:k], skip_special_tokens=True).strip()
                    out[i] = (text, k, not d) + ((tok.decode(row[:k], skip_special_tokens=True).strip(),)
                                                 if forced else ()) + ((row[:k],) if return_ids else ())
        return out

    def _batch(self, ids, pre, forced, steer, vec, max_new):
        """[(generated token ids, n_tokens, finished)]; the last forced[i] tokens of ids[i] are a forced start of
        the answer, which takes forced[i] of the max_new answer tokens of row i."""
        n = max(map(len, ids))
        x = torch.tensor([[self.tok.pad_token_id] * (n - len(r)) + r for r in ids], device="cuda")
        mask = torch.tensor([[0] * (n - len(r)) + [1] * len(r) for r in ids], device="cuda")
        span = Span(start=torch.tensor([n - len(r) + p for r, p in zip(ids, pre)], device="cuda")[:, None],
                    first=torch.tensor([n - len(r) + 1 for r in ids], device="cuda")[:, None],
                    stop=torch.tensor([n - f for f in forced], device="cuda")[:, None])
        budget = torch.tensor([max_new - f for f in forced], device="cuda")
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        st = {"vec": vec}  # the intervention's state of the rows still generating
        handles = steer.hooks(self, st, span) if steer else []
        try:
            o = self.model(input_ids=x, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
            cache, logits = o.past_key_values, o.logits[:, -1]
            B = len(ids)
            active = torch.arange(B, device="cuda")
            tokens = torch.full((B, max_new), self.tok.pad_token_id, dtype=torch.long, device="cuda")
            n_tok = torch.zeros(B, dtype=torch.long, device="cuda")
            done = torch.zeros(B, dtype=torch.bool, device="cuda")
            for step in range(max_new):
                nxt = logits.argmax(-1)
                tokens[active, step] = nxt
                fin = torch.isin(nxt, self.eos)
                n_tok[active] += (~fin).long()
                done[active[fin]] = True
                fin |= n_tok[active] >= budget[active]  # out of answer tokens (only before max_new with a prefix)
                if fin.all() or step == max_new - 1:
                    break
                if fin.any():  # finished rows leave the batch and the KV cache
                    keep = (~fin).nonzero().squeeze(1)
                    cache.batch_select_indices(keep)
                    active, nxt, mask, pos = active[keep], nxt[keep], mask[keep], pos[keep]
                    if st["vec"] is not None:
                        st["vec"] = st["vec"][keep]
                mask = torch.cat([mask, mask.new_ones(len(mask), 1)], 1)
                pos = pos[:, -1:] + 1
                o = self.model(input_ids=nxt[:, None], attention_mask=mask, position_ids=pos,
                               past_key_values=cache, use_cache=True)
                cache, logits = o.past_key_values, o.logits[:, -1]
        finally:
            for h in handles:
                h.remove()
        return list(zip(tokens.tolist(), n_tok.tolist(), done.tolist()))
