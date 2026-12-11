"""Instruction vs language steering on MGSM (zero-shot, Llama-3.1-8B-Instruct), 10 target languages.

The question is the only user message; greedy decoding, at most 2048 new tokens. Arms, for target T:
  english                   the English question (the reference; target language English)
  native                    the question in T
  instruction               the English question + "\n\nAnswer in <T>."
  steer                     the English question, + alpha * v_(en->T)(l)
  instruction_steer         the instruction prompt, + alpha * v_(en->T)(l)
  steer_prompt, instruction_steer_prompt   the same, but steering the prompt only
v_(en->T)(l) = mu_T(l) - mu_en(l), the mean output of block l over the tokens (BOS excluded) of the 997
FLORES-200 dev sentences in T and in English. All-token steering adds the vector at every position from the
start of the user message onward and at every generated token; prompt-only steering adds it from the start
of the user message to the end of the prompt only.

Split: the 250 MGSM items sorted by crc32(id); the first 50 are dev, the other 200 test, the same items in
every language. Stages (each skips work whose output already exists):
  vectors   the steering vectors of every language at the grid layers -> results/generations/vectors.pt
  dev       english, native and instruction, and each steering arm over layer x alpha, on dev; a unit is
            one configuration over all 10 languages -> results/generations/dev/<unit>.jsonl
  test      every arm on test, the steering arms at the setting chosen on dev (analyse.py --select ->
            results/generations/chosen.json); a unit is one arm in one language -> .../test/<unit>.jsonl
Several workers can share a stage (--worker k): each claims the next free unit by creating a file under
results/generations/claims/<job id>/, so units are spread over GPUs as they free up. A unit's output does
not depend on which worker ran it: its prompts are batched the same way every time (sorted by length, at
most MAX_BATCH per batch). In a batch, a row leaves the batch and the KV cache once it has finished.

Usage: see README.md (one job runs every stage).
"""
import argparse
import functools
import io
import json
import os
import sys
import tarfile
import zlib
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src/icl"))
import model as icl_model  # noqa: E402  (registers the "sdpa_gqa_decode" attention)
from tasks import MGSM  # noqa: E402

GEN = HERE / "results/generations"
FLORES = ROOT / "data/raw_data/flores/flores200_dataset.tar.gz"
FLORES_CODE = {"en": "eng_Latn", "bn": "ben_Beng", "de": "deu_Latn", "es": "spa_Latn", "fr": "fra_Latn",
               "ja": "jpn_Jpan", "ru": "rus_Cyrl", "sw": "swh_Latn", "te": "tel_Telu", "th": "tha_Thai",
               "zh": "zho_Hans"}
NAMES = {"bn": "Bengali", "de": "German", "es": "Spanish", "fr": "French", "ja": "Japanese", "ru": "Russian",
         "sw": "Swahili", "te": "Telugu", "th": "Thai", "zh": "Chinese"}
LANGS = tuple(NAMES)
# Models: Hugging Face id, the end-of-turn token of the chat template, and the steering-layer grid (1-indexed
# blocks). This experiment uses Llama; ../mgsm_crosslingual uses any of them. Gemma 3 interleaves 5 sliding-window
# (1024-token) attention blocks with one full-attention block; its grid is the full-attention blocks in 25-75% of
# its depth.
MODELS = {"llama-3.1-8b": dict(hf="meta-llama/Llama-3.1-8B-Instruct", eot="<|eot_id|>", layers=(8, 12, 16, 20, 24)),
          "qwen3-8b": dict(hf="Qwen/Qwen3-8B", eot="<|im_end|>", layers=(8, 12, 16, 20, 24, 28)),
          "qwen3-32b": dict(hf="Qwen/Qwen3-32B", eot="<|im_end|>", layers=(16, 24, 32, 40, 48)),
          "gemma3-12b": dict(hf="google/gemma-3-12b-it", eot="<end_of_turn>", layers=(12, 18, 24, 30, 36))}
MODEL = MODELS["llama-3.1-8b"]["hf"]
MAX_NEW, MAX_BATCH = 2048, 128
N_DEV = 50
LAYERS, ALPHAS = MODELS["llama-3.1-8b"]["layers"], (0.25, 0.5, 1, 2, 3)
STEER_ARMS = ("steer", "instruction_steer", "steer_prompt", "instruction_steer_prompt")


def split():
    """{"dev": [row], "test": [row]}: the MGSM rows sorted by crc32(id), the first N_DEV are dev."""
    rows = sorted(MGSM().rows, key=lambda r: (zlib.crc32(r["id"].encode()), r["id"]))
    return {"dev": rows[:N_DEV], "test": rows[N_DEV:]}


def prompt(arm, row, lang):
    q_en = row["text"]["en"]["question"]
    if arm == "native":
        return row["text"][lang]["question"]
    if arm.startswith("instruction"):
        return f"{q_en}\n\nAnswer in {NAMES[lang]}."
    return q_en  # english, steer, steer_prompt


def flores(lang):
    with tarfile.open(FLORES) as t:
        f = t.extractfile(f"./flores200_dataset/dev/{FLORES_CODE[lang]}.dev")
        return [l.rstrip("\n") for l in io.TextIOWrapper(f, encoding="utf-8")]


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
    def __init__(self, name=MODEL):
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
    def generate(self, texts, layer=None, vecs=None, prompt_only=False, system=None, prefix=None, recover=None,
                 return_ids=False, lape=None, last_only=False):
        """Greedy chat responses [(text, n_tokens, capped)]. texts[i] is the user message, system[i] (if given) a
        system message before it. With a layer, row i adds vecs[i] to the output of that block (1-indexed) from
        the start of its user message onward, and at every generated token unless prompt_only. With a tuple of
        layers, vecs[i] is [len(layers), d] and block layers[k] adds vecs[i][k], with the same positions.
        With prefix (token ids per row, possibly empty), row i's answer starts with prefix[i] (forced; part of
        the answer, so not steered when prompt_only) and the model continues it, within MAX_NEW answer tokens in
        all; then each result is (answer, n_tokens, capped, continuation), the answer being prefix +
        continuation and n_tokens counting the continuation.
        With return_ids, each result ends with the generated token ids (the continuation's, with prefix).
        With last_only (and prompt_only, a layer), the vector is added at the last prompt position only (the last
        token of the assistant header, the position the first answer token is predicted from), not at the earlier
        prompt positions.
        With recover=dict(alpha=, restore_norm=) (and no layer), ReCoVeR's training-free steering (Sterz et al.
        2025, the "naive" arithmetic of recover/steering.py, reimplemented): vecs[i] is [n_layers + 1, d], the
        difference r_T - r_S of the mean hidden states (index 0: the embeddings), and every block j adds
        alpha * vecs[i][j] / |vecs[i][j]| to its output at every position but the first token of the prompt, and
        at every generated token unless prompt_only; with restore_norm, each output is then rescaled to the norm
        of the block's unsteered output, at every position (see recover_hook).
        With lape (and no layer), the LAPE neuron intervention of CLaS-Bench (../lape/neurons.py): vecs[i] is the
        pair (S, T) of row i, lape(pairs) gives (keep, add) [n_layers, len(pairs), inter] and every MLP's
        activation act(gate) of row i becomes act * keep[:, k] + add[:, k], k the index of its pair, at every
        position (prompt and generated tokens)."""
        tok = self.tok
        ps = chat(tok, texts, system)
        forced, prefix = prefix is not None, prefix or [[] for _ in texts]
        ids = [tok(p, add_special_tokens=False).input_ids + f for p, f in zip(ps, prefix)]
        pre = [len(tok(p[:p.index(t)], add_special_tokens=False).input_ids) for p, t in zip(ps, texts)]
        order = sorted(range(len(texts)), key=lambda i: (len(ids[i]), i))
        out = [None] * len(texts)
        if lape:
            assert not layer and not recover and not prompt_only
            pairs = sorted(set(vecs))
            tables = lape(pairs)
        assert not last_only or (layer and prompt_only and not recover and not lape)
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            for s in range(0, len(order), MAX_BATCH):
                b = order[s:s + MAX_BATCH]
                if lape:  # [B]: the index of each row's pair
                    v = torch.tensor([pairs.index(vecs[i]) for i in b], device="cuda")
                elif recover:  # [B, n_layers + 1, d], float32 as in ReCoVeR
                    v = torch.stack([vecs[i] for i in b]).to("cuda", torch.float32)
                    v = v / torch.linalg.norm(v, dim=-1, keepdim=True) * recover["alpha"]
                else:
                    v = torch.stack([vecs[i] for i in b]).to("cuda", torch.bfloat16) if layer else None
                    v = v[:, None] if layer and not isinstance(layer, tuple) else v  # [B, 1 or len(layers), d]
                for i, (row, k, d) in zip(b, self._batch([ids[i] for i in b], [pre[i] for i in b],
                                                       [len(prefix[i]) for i in b], layer, v, prompt_only,
                                                       recover, tables if lape else None, last_only)):
                    text = tok.decode(prefix[i] + row[:k], skip_special_tokens=True).strip()
                    out[i] = (text, k, not d) + ((tok.decode(row[:k], skip_special_tokens=True).strip(),)
                                                 if forced else ()) + ((row[:k],) if return_ids else ())
        return out

    def recover_hooks(self, st, start, stop, prompt_only, restore_norm):
        """Forward hooks on every block for ReCoVeR (see generate): st["vec"] is [B, n_layers + 1, d] (float32, already
        alpha * unit vectors), start [B, 1] the first steered position of each row in the prefill (the position
        after its first token), stop [B, 1] the end of its prompt. The arithmetic follows naive_steer in
        recover/steering.py (commit 4c6eb4d) operation by operation: (h + v) in float32, cast back to h's dtype,
        then with restore_norm out / |out| * |h| in that dtype."""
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

        return [b.register_forward_hook(functools.partial(hook, j)) for j, b in enumerate(self.blocks)]

    def lape_hooks(self, st, keep, add):
        """Forward hooks on every MLP's activation function for LAPE (see generate): st["vec"] [B] is each row's
        index into keep and add [n_layers, K, inter] (bf16). Llama, Qwen3 and Gemma 3 compute their MLP as
        down_proj(act_fn(gate_proj(x)) * up_proj(x)), each block with its own act_fn module."""
        def hook(j, mod, args, o):
            k = st["vec"]
            return o * keep[j].index_select(0, k)[:, None] + add[j].index_select(0, k)[:, None]

        return [b.mlp.act_fn.register_forward_hook(functools.partial(hook, j)) for j, b in enumerate(self.blocks)]

    def _batch(self, ids, pre, forced, layer, vec, prompt_only, recover=None, lape=None, last_only=False):
        """[(generated token ids, n_tokens, finished)]; the last forced[i] tokens of ids[i] are a forced start of
        the answer, which takes forced[i] of the MAX_NEW answer tokens of row i."""
        n = max(map(len, ids))
        x = torch.tensor([[self.tok.pad_token_id] * (n - len(r)) + r for r in ids], device="cuda")
        mask = torch.tensor([[0] * (n - len(r)) + [1] * len(r) for r in ids], device="cuda")
        start = torch.tensor([n - len(r) + p for r, p in zip(ids, pre)], device="cuda")[:, None]
        stop = torch.tensor([n - f for f in forced], device="cuda")[:, None]  # the end of the prompt
        if last_only:  # steer the last prompt position only
            start = stop - 1
        budget = torch.tensor([MAX_NEW - f for f in forced], device="cuda")
        pos = (mask.cumsum(1) - 1).clamp(min=0)
        st = {"vec": vec}  # the steering vectors of the rows still generating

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

        if lape:
            handles = self.lape_hooks(st, *lape)
        elif recover:
            first = torch.tensor([n - len(r) + 1 for r in ids], device="cuda")[:, None]  # after each row's first token
            handles = self.recover_hooks(st, first, stop, prompt_only, recover["restore_norm"])
        else:
            ls = layer if isinstance(layer, tuple) else (layer,) if layer else ()
            handles = [self.blocks[l - 1].register_forward_hook(functools.partial(hook, k)) for k, l in enumerate(ls)]
        try:
            o = self.model(input_ids=x, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
            cache, logits = o.past_key_values, o.logits[:, -1]
            B = len(ids)
            active = torch.arange(B, device="cuda")
            tokens = torch.full((B, MAX_NEW), self.tok.pad_token_id, dtype=torch.long, device="cuda")
            n_tok = torch.zeros(B, dtype=torch.long, device="cuda")
            done = torch.zeros(B, dtype=torch.bool, device="cuda")
            for step in range(MAX_NEW):
                nxt = logits.argmax(-1)
                tokens[active, step] = nxt
                fin = torch.isin(nxt, self.eos)
                n_tok[active] += (~fin).long()
                done[active[fin]] = True
                fin |= n_tok[active] >= budget[active]  # out of answer tokens (only before MAX_NEW with a prefix)
                if fin.all() or step == MAX_NEW - 1:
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


def units(stage):
    """{unit name: (arm, layer, alpha, [(row, lang)])} of a stage."""
    sp = split()
    if stage == "dev":
        items = lambda: [(r, L) for L in LANGS for r in sp["dev"]]
        u = {"english": ("english", None, None, [(r, "en") for r in sp["dev"]]),
             "native": ("native", None, None, items()), "instruction": ("instruction", None, None, items())}
        for arm in STEER_ARMS:
            for l in LAYERS:
                for a in ALPHAS:
                    u[f"{arm}_L{l}_a{a}"] = (arm, l, a, items())
        return u
    chosen = json.loads((GEN / "chosen.json").read_text())
    u = {"english": ("english", None, None, [(r, "en") for r in sp["test"]])}
    for L in LANGS:
        for arm in ("native", "instruction") + STEER_ARMS:
            l, a = (chosen[arm]["layer"], chosen[arm]["alpha"]) if arm in STEER_ARMS else (None, None)
            u[f"{arm}_{L}"] = (arm, l, a, [(r, L) for r in sp["test"]])
    return u


def run_unit(M, vecs, arm, layer, alpha, items):
    texts = [prompt(arm, r, L) for r, L in items]
    po = arm.endswith("_prompt")
    v = [alpha * vecs[L][layer] for _, L in items] if layer else None
    res = M.generate(texts, layer, v, po)
    task = MGSM()
    return [dict(id=r["id"], lang=L, arm=arm, layer=layer, alpha=alpha, prompt_only=po, answer=r["answer"],
                 pred=task.parse(s), input=t, response=s, n_tokens=k, capped=c)
            for (r, L), t, (s, k, c) in zip(items, texts, res)]


def claim(stage, name):
    d = GEN / "claims" / os.environ.get("SLURM_JOB_ID", "local") / stage
    d.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(d / name, os.O_CREAT | os.O_EXCL))
        return True
    except FileExistsError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("vectors", "dev", "test"))
    args = ap.parse_args()
    GEN.mkdir(parents=True, exist_ok=True)
    M = Model()
    if args.stage == "vectors":
        if not (GEN / "vectors.pt").exists():
            mu = {L: M.mean_states(flores(L)) for L in ("en",) + LANGS}
            torch.save({L: {l: (mu[L][l] - mu["en"][l]).cpu() for l in LAYERS} for L in LANGS}, GEN / "vectors.pt")
        return
    vecs = torch.load(GEN / "vectors.pt")
    out = GEN / args.stage
    out.mkdir(exist_ok=True)
    for name, (arm, layer, alpha, items) in units(args.stage).items():
        if (out / f"{name}.jsonl").exists() or not claim(args.stage, name):
            continue
        rows = run_unit(M, vecs, arm, layer, alpha, items)
        tmp = out / f".{name}.jsonl.tmp"
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        tmp.rename(out / f"{name}.jsonl")
        print(f"{args.stage} {name}: acc {sum(r['pred'] is not None and abs(r['pred'] - r['answer']) < 1e-6 for r in rows) / len(rows):.2f}"
              f" capped {sum(r['capped'] for r in rows)} | {rows[0]['response'][:60]!r}", flush=True)


if __name__ == "__main__":
    main()
