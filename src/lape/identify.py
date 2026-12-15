"""LAPE language-specific neurons (Tang et al., ACL 2024; code github.com/RUCAIBox/Language-Specific-Neurons @ fdeca23)
as a steering baseline, with the identification and the intervention of CLaS-Bench (Gurgurov et al., 2026; code
github.com/d-gurgurov/CLaS-Bench @ 72ca457: identification/lape_activation.py, identification/lape_identify.py,
3-lape_generate.py), reimplemented on Hugging Face models (checked against their code by lape.check). This module
records the activations and identifies the neurons; lape.hooks is the intervention.

Recording (lape_activation.py). For each language, the text of Wikipedia articles (the corpus of Tang et al.; CLaS-Bench
uses CulturaX, which is gated) is tokenized without special tokens, concatenated up to N_TOKENS tokens, cut to a
multiple of CHUNK and run through the model in sequences of CHUNK tokens. For every MLP neuron (the
intermediate units, act(gate) * up), it counts the tokens where act(gate) > 0 (over_zero) and averages act(gate)
over the tokens (average_activations), act being the model's own (SiLU for Llama and Qwen3, tanh-approximated GELU for
Gemma 3).

Identification (lape_identify.py, function activation, as is): the activation probability p(neuron, L) = over_zero / n;
the entropy of p over the languages, normalised to sum to 1; neurons whose p exceeds the 95th percentile of all p
in no language are dropped (filter_rate 0.95); the top_rate fraction of all neurons with the lowest entropy is kept,
and each is assigned to every language whose p exceeds the same 95th percentile (activation_bar 0.95).
masks[L][layer] is a LongTensor of neuron indices, the languages in the order of LANGS.

The intervention (3-lape_generate.py) is in lape.hooks.
CLaS-Bench's grid (3-lape-1..4.sh) is method {additive, replacement} x {activate T only, deactivate S + activate T} x
neuron ratio (top_rate) {1, 3, 5}%: CONFIGS.

Deviations from CLaS-Bench, for our setting: one neuron set per model over the 14 languages of our benchmarks (LANGS;
theirs: 32 languages), so that the entropy is over the languages we steer between; Wikipedia instead of CulturaX (as
Tang et al.); sequences of CHUNK = 4096 tokens (as Tang et al., at Llama-2's context length; CLaS-Bench uses the
model's maximum context length, 128k for Llama-3.1, which none of our prompts or answers come near); Hugging Face
instead of vLLM.

Usage:
  python -m langsteer.data wikipedia                                       # the corpus -> data/raw_data/wikipedia/
  python -m langsteer.run --models <model> --gpus <n> lape.identify work   # record every language (one task per
                                       # language), then identify -> experiments/results/lape/<model>/
"""
import argparse
import functools
import json
import random
import sys
import time

import torch

from langsteer import pipeline
from langsteer.paths import RAW, RESULTS

LANGS = ("en", "bn", "de", "es", "fr", "ja", "ru", "sw", "te", "th", "zh", "hi", "tr", "ar")
N_TOKENS = 10_000_000  # per language, as CLaS-Bench (identification/0-load_data.py)
CHUNK = 4096
SEED = 42
TOP_RATES = {1: 0.01, 3: 0.03, 5: 0.05}  # neuron ratio (%) -> top_rate
FILTER_RATE = ACTIVATION_BAR_RATIO = 0.95
# (method, deactivate S, neuron ratio %), CLaS-Bench's 3-lape-1..4.sh, in the order of the tie-break: the smaller
# ratio, then activation only, then additive
CONFIGS = tuple((m, d, r) for r in TOP_RATES for d in (False, True) for m in ("additive", "replacement"))
WIKI_REPO, WIKI_REV, WIKI_DUMP = "wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa", "20231101"
WIKI = RAW / "wikipedia"


def res(model):
    return RESULTS / "lape" / model


def config_name(cfg):
    m, d, r = cfg
    return f"{m}_{'deact' if d else 'act'}_{r}"


# ---------------------------------------------------------------- corpus and recording
def wiki_texts(lang):
    """The article texts of the first parquet shard of Wikipedia (20231101) in lang, in the order of the file
    (downloaded beforehand: python -m langsteer.data wikipedia)."""
    import pyarrow.parquet as pq
    (path,) = (WIKI / f"{WIKI_DUMP}.{lang}").glob("train-00000-of-*.parquet")
    return pq.read_table(path, columns=["text"]).column("text").to_pylist()


def download():
    """The first parquet shard of every language -> data/raw_data/wikipedia/<dump>.<lang>/."""
    from huggingface_hub import HfApi, hf_hub_download
    for L in LANGS:
        files = HfApi().list_repo_tree(WIKI_REPO, path_in_repo=f"{WIKI_DUMP}.{L}", repo_type="dataset",
                                       revision=WIKI_REV)
        first = min(f.path for f in files if f.path.split("/")[-1].startswith("train-00000-of-"))
        print(hf_hub_download(WIKI_REPO, first, repo_type="dataset", revision=WIKI_REV, local_dir=WIKI))


def corpus(lang, tok):
    """[N_TOKENS] token ids: the articles in a random order (seed SEED), empty ones skipped, tokenized without
    special tokens and concatenated, the last one cut at N_TOKENS (as CLaS-Bench's 0-load_data.py, which takes
    CulturaX documents in a buffer-shuffled order)."""
    texts = wiki_texts(lang)
    order = list(range(len(texts)))
    random.Random(SEED).shuffle(order)
    ids = []
    for i in order:
        t = texts[i]
        if t is None or t.strip() == "":
            continue
        ids.extend(tok.encode(t, add_special_tokens=False))
        if len(ids) >= N_TOKENS:
            break
    assert len(ids) >= N_TOKENS, (lang, len(ids))
    return torch.tensor(ids[:N_TOKENS], dtype=torch.long)


def act_fns(M):
    return [b.mlp.act_fn for b in M.blocks]


@torch.inference_mode()
def record(M, ids, bs=8):
    """lape_activation.py's statistics of the token ids ids (cut to a multiple of CHUNK, in sequences of CHUNK):
    dict(n, over_zero [layers, inter] int32, average_activations [layers, inter] float32, activation_counts)."""
    c = M.model.config.get_text_config()
    L, I = c.num_hidden_layers, c.intermediate_size
    over_zero = torch.zeros(L, I, dtype=torch.int32, device="cuda")
    sums = torch.zeros(L, I, dtype=torch.float32, device="cuda")
    counts = torch.zeros(L, I, dtype=torch.int32, device="cuda")

    def hook(j, mod, args, o):  # as llama_forward / gemma2_forward of lape_activation.py, on [B, T, inter]
        a = o.float()
        over_zero[j, :] += (a > 0).sum(dim=(0, 1))
        sums[j, :] += a.sum(dim=(0, 1))
        counts[j, :] += a.size(0) * a.size(1)

    n = min(ids.size(0), 99999744) // CHUNK * CHUNK
    x = ids[:n].reshape(-1, CHUNK)
    handles = [f.register_forward_hook(lambda mod, a, o, j=j: hook(j, mod, a, o)) for j, f in enumerate(act_fns(M))]
    try:
        for i in range(0, x.size(0), bs):
            M.decoder(input_ids=x[i:i + bs].cuda(), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return dict(n=n, over_zero=over_zero.cpu(), average_activations=(sums / counts.float()).cpu(),
                activation_counts=counts.cpu())


# ---------------------------------------------------------------- identification
def identify(over_zero, n, top_rate):
    """lape_identify.py's activation() (as is, without its prints and file output): over_zero [layers, inter, langs],
    n [langs] -> masks[lang][layer] (LongTensor), the languages in the order of the last dimension."""
    filter_rate = FILTER_RATE
    activation_bar_ratio = ACTIVATION_BAR_RATIO
    num_layers = over_zero.size(0)
    activation_probs = over_zero / n  # [layer, inter, lang]
    normed_activation_probs = activation_probs / activation_probs.sum(dim=-1, keepdim=True)
    normed_activation_probs[torch.isnan(normed_activation_probs)] = 0
    log_probs = torch.where(normed_activation_probs > 0, normed_activation_probs.log(), 0)
    entropy = -torch.sum(normed_activation_probs * log_probs, dim=-1)
    largest = False
    if torch.isnan(entropy).sum():
        raise ValueError("nan entropy")
    flattened_probs = activation_probs.flatten()
    top_prob_value = flattened_probs.kthvalue(round(len(flattened_probs) * filter_rate)).values.item()
    top_position = (activation_probs > top_prob_value).sum(dim=-1)
    entropy[top_position == 0] = -torch.inf if largest else torch.inf
    flattened_entropy = entropy.flatten()
    top_entropy_value = round(len(flattened_entropy) * top_rate)
    _, index = flattened_entropy.topk(top_entropy_value, largest=largest)
    row_index = index // entropy.size(1)
    col_index = index % entropy.size(1)
    selected_probs = activation_probs[row_index, col_index]  # [n, lang]
    selected_probs = selected_probs.transpose(0, 1)
    activation_bar = flattened_probs.kthvalue(round(len(flattened_probs) * activation_bar_ratio)).values.item()
    lang, indice = torch.where(selected_probs > activation_bar)
    merged_index = torch.stack((row_index, col_index), dim=-1)
    final_indice = []
    # their split by bincount(lang) drops the languages after the last one with a neuron: none may be missing
    assert lang.unique().numel() == over_zero.size(-1), "a language has no neuron"
    for _, index in enumerate(indice.split(torch.bincount(lang).tolist())):
        lang_index = [tuple(row.tolist()) for row in merged_index[index]]
        lang_index.sort()
        layer_index = [[] for _ in range(num_layers)]
        for l, h in lang_index:
            layer_index[l].append(h)
        for l, h in enumerate(layer_index):
            layer_index[l] = torch.tensor(h).long()
        final_indice.append(layer_index)
    return final_indice


def load_activations(model, langs=LANGS):
    """(over_zero [layers, inter, langs], n [langs], average_activations [layers, inter, langs])."""
    d = [torch.load(res(model) / "activations" / f"activation.{L}.pt") for L in langs]
    return (torch.stack([x["over_zero"] for x in d], -1), torch.tensor([x["n"] for x in d]),
            torch.stack([x["average_activations"] for x in d], -1))


def masks_path(model, ratio):
    return res(model) / "masks" / f"lape-{ratio}.pt"


def averages_path(model, ratio):
    """The average activations that the intervention adds, only those of each language's own neurons (the full
    tables are in activations/, hundreds of MB): {"inter": intermediate size, "values": [lang][layer]}, aligned with
    the masks of the same ratio."""
    return res(model) / "masks" / f"lape-{ratio}-avg.pt"


def mask_averages(masks, avg):
    """avg [layers, inter, langs] at the neurons of masks[lang][layer], for averages_path."""
    return {"inter": avg.size(1), "values": [[avg[l, m, k].clone() for l, m in enumerate(masks[k])]
                                             for k in range(len(masks))]}


def summary(model, masks):
    """results/<model>/neurons.json: the number of neurons per language and ratio, per layer and in all, and the
    statistics of the recording; masks {ratio: masks}."""
    oz, n, avg = load_activations(model)
    out = {"langs": LANGS, "n_tokens": n.tolist(), "chunk": CHUNK, "layers": oz.size(0), "inter": oz.size(1),
           "ratios": {}}
    for r in TOP_RATES:
        m = masks[r]
        out["ratios"][r] = {L: dict(total=sum(len(x) for x in m[i]), per_layer=[len(x) for x in m[i]])
                            for i, L in enumerate(LANGS)}
        out["ratios"][r]["selected"] = len({(l, int(h)) for lm in m for l, x in enumerate(lm) for h in x})
    (res(model) / "neurons.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{model}: neurons per language (ratio 1/3/5%):")
    for i, L in enumerate(LANGS):
        print(f"  {L} " + " ".join(f"{out['ratios'][r][L]['total']:>6}" for r in TOP_RATES), flush=True)


def stages(model):
    """Recording, one task per language (GPU), then the identification of every ratio (CPU), whose output is the
    masks of the last ratio (written last, after neurons.json)."""
    from langsteer.model import Model
    R = res(model)
    M = functools.cache(lambda: Model(model))

    def record_task(L):
        def run():
            t0 = time.time()
            ids = corpus(L, M().tok)
            t1 = time.time()
            d = record(M(), ids)
            pipeline.save_torch(R / "activations" / f"activation.{L}.pt", d)
            print(f"{model} {L}: {d['n']} tokens (corpus {t1 - t0:.0f} s, forward {time.time() - t1:.0f} s); "
                  f"mean P(act > 0) {(d['over_zero'].double() / d['n']).mean():.4f}", flush=True)
        return pipeline.Task(f"record_{L}", R / "activations" / f"activation.{L}.pt", run)

    def identify_all():
        oz, n, avg = load_activations(model)
        masks = {r: identify(oz, n, rate) for r, rate in TOP_RATES.items()}
        summary(model, masks)
        for r in TOP_RATES:  # the last mask last: it marks the task done
            pipeline.save_torch(averages_path(model, r), mask_averages(masks[r], avg))
            pipeline.save_torch(masks_path(model, r), masks[r])

    return [pipeline.Stage("record", lambda: [record_task(L) for L in LANGS], until=masks_path(model, max(TOP_RATES))),
            pipeline.Stage("identify", lambda: [pipeline.Task("identify", masks_path(model, max(TOP_RATES)),
                                                               identify_all, gpu=False)], gpu=False)]


def ready(model):
    """Whether the neurons of model are identified."""
    return all(masks_path(model, r).exists() for r in TOP_RATES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("download", "work"))
    a = ap.parse_args()
    if a.stage == "download":
        return download()
    from langsteer.models import selected
    model = selected()
    sys.exit(pipeline.work(stages(model), res(model) / "claims"))


if __name__ == "__main__":
    main()
