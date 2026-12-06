"""LAPE language-specific neurons (Tang et al., ACL 2024; code github.com/RUCAIBox/Language-Specific-Neurons @ fdeca23)
as a steering baseline, with the identification and the intervention of CLaS-Bench (Gurgurov et al., 2026; code
github.com/d-gurgurov/CLaS-Bench @ 72ca457: identification/lape_activation.py, identification/lape_identify.py,
3-lape_generate.py), reimplemented on Hugging Face models (checked against their code by check.py).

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

Intervention (3-lape_generate.py, function factory_llama / factory_gemma2): in every MLP, at every position (the
prompt with its chat template, and every generated token), on act(gate) before the product with up:
  - with deactivation, the neurons of the source language S are set to 0 (index_fill_ with deactivation_strength 0;
    without it, --no_deactivation, they are left alone);
  - then the neurons of the target language T get, with strength 1, "additive": += avg(T), "replacement": = avg(T),
    avg(T) = average_activations[layer, neuron, T] cast to the activation's dtype (bf16).
Per row this is act' = act * keep + add (keep 0 on the deactivated neurons, and for replacement on T's; add avg(T) on
T's, 0 elsewhere), with the same bf16 rounding as the in-place operations (check.py: bit-identical MLP outputs).
CLaS-Bench's grid (3-lape-1..4.sh) is method {additive, replacement} x {activate T only, deactivate S + activate T} x
neuron ratio (top_rate) {1, 3, 5}%: CONFIGS.

Deviations from CLaS-Bench, for our setting: one neuron set per model over the 14 languages of our benchmarks (LANGS;
theirs: 32 languages), so that the entropy is over the languages we steer between; Wikipedia instead of CulturaX (as
Tang et al.); sequences of CHUNK = 4096 tokens (as Tang et al., at Llama-2's context length; CLaS-Bench uses the
model's maximum context length, 128k for Llama-3.1, which none of our prompts or answers come near); Hugging Face
instead of vLLM.

Usage:
  python src/experiments/lape/neurons.py download          # the corpus (login node)
  python src/experiments/lape/neurons.py work <model>      # record every language, then identify (Slurm; one process
                                                           # per GPU, sharing the languages through claim files)
"""
import argparse
import json
import os
import random
import sys
import threading
import time
import uuid
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "mgsm_steering"))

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
SHARED_HUB = "/shared/workspace/povejmo/huggingface_cache/hub"  # the corpus, whatever HF_HUB_CACHE the model needs
STALE = 15 * 60


def res(model):
    return HERE / "results" / model


def config_name(cfg):
    m, d, r = cfg
    return f"{m}_{'deact' if d else 'act'}_{r}"


# ---------------------------------------------------------------- corpus and recording
def wiki_texts(lang):
    """The article texts of the first parquet shard of Wikipedia (20231101) in lang, in the order of the file
    (downloaded beforehand: neurons.py download)."""
    import pyarrow.parquet as pq
    snap = Path(SHARED_HUB) / f"datasets--{WIKI_REPO.replace('/', '--')}" / "snapshots" / WIKI_REV / f"{WIKI_DUMP}.{lang}"
    (path,) = snap.glob("train-00000-of-*.parquet")
    return pq.read_table(path, columns=["text"]).column("text").to_pylist()


def download():
    """The first parquet shard of every language into the shared cache (on the login node)."""
    from huggingface_hub import HfApi, hf_hub_download
    for L in LANGS:
        files = HfApi().list_repo_tree(WIKI_REPO, path_in_repo=f"{WIKI_DUMP}.{L}", repo_type="dataset",
                                       revision=WIKI_REV)
        first = min(f.path for f in files if f.path.split("/")[-1].startswith("train-00000-of-"))
        print(hf_hub_download(WIKI_REPO, first, repo_type="dataset", revision=WIKI_REV, cache_dir=SHARED_HUB))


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


# ---------------------------------------------------------------- intervention
class Lape:
    """The intervention of one configuration for Model.generate(lape=...): called with pairs [(S, T)], it returns
    (keep, add) [layers, len(pairs), inter] (bf16, on the GPU) with act' = act * keep[l, k] + add[l, k] for a row
    of pair k (see the module docstring)."""

    def __init__(self, masks, avg, method, deactivate):
        """masks[lang][layer] and avg [layers, inter, langs] float32, the languages in the order of LANGS."""
        assert method in ("additive", "replacement"), method
        self.masks, self.avg, self.method, self.deactivate = masks, avg, method, deactivate
        assert len(self.masks) == len(LANGS) == self.avg.size(-1)

    @classmethod
    def load(cls, model, method, deactivate, ratio):
        return cls(torch.load(masks_path(model, ratio)), load_activations(model)[2], method, deactivate)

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


def setting(model, chosen):
    """The Lape of a chosen.json ({method, deactivate, ratio})."""
    return Lape.load(model, chosen["method"], chosen["deactivate"], chosen["ratio"])


# ---------------------------------------------------------------- tasks
class Claim:
    """An exclusive claim on a task, kept fresh by a heartbeat thread while held (as ../mgsm_crosslingual/recover.py)."""

    def __init__(self, path):
        self.path, self.stop = path, threading.Event()

    def take(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and time.time() - self.path.stat().st_mtime > STALE:
            try:
                self.path.rename(self.path.with_name(f"{self.path.name}.stale.{uuid.uuid4().hex[:8]}"))
            except FileNotFoundError:
                return False
        try:
            os.close(os.open(self.path, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            return False
        threading.Thread(target=self._beat, daemon=True).start()
        return True

    def running(self):
        return self.path.exists() and time.time() - self.path.stat().st_mtime <= STALE

    def _beat(self):
        while not self.stop.wait(60):
            self.path.touch()

    def release(self):
        self.stop.set()


def save(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    torch.save(obj, tmp)
    tmp.rename(path)


def summary(model):
    """results/<model>/neurons.json: the number of neurons per language and ratio, per layer and in all, and the
    statistics of the recording."""
    oz, n, avg = load_activations(model)
    out = {"langs": LANGS, "n_tokens": n.tolist(), "chunk": CHUNK, "layers": oz.size(0), "inter": oz.size(1),
           "ratios": {}}
    for r in TOP_RATES:
        m = torch.load(masks_path(model, r))
        out["ratios"][r] = {L: dict(total=sum(len(x) for x in m[i]), per_layer=[len(x) for x in m[i]])
                            for i, L in enumerate(LANGS)}
        out["ratios"][r]["selected"] = len({(l, int(h)) for lm in m for l, x in enumerate(lm) for h in x})
    (res(model) / "neurons.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"{model}: neurons per language (ratio 1/3/5%):")
    for i, L in enumerate(LANGS):
        print(f"  {L} " + " ".join(f"{out['ratios'][r][L]['total']:>6}" for r in TOP_RATES), flush=True)


def work(model):
    """Record every language not recorded yet (claimed per language), then identify the masks of every ratio."""
    from generate import MODELS, Model
    from transformers import AutoTokenizer
    R = res(model)
    M = None
    while True:
        todo = [L for L in LANGS if not (R / "activations" / f"activation.{L}.pt").exists()]
        took = False
        for L in todo:
            c = Claim(R / "claims" / f"record_{L}")
            if not c.take():
                continue
            took = True
            try:
                M = M or Model(MODELS[model]["hf"])
                t0 = time.time()
                ids = corpus(L, M.tok)
                t1 = time.time()
                d = record(M, ids)
                save(d, R / "activations" / f"activation.{L}.pt")
                print(f"{model} {L}: {d['n']} tokens (corpus {t1 - t0:.0f} s, forward {time.time() - t1:.0f} s); "
                      f"mean P(act > 0) {(d['over_zero'].double() / d['n']).mean():.4f}", flush=True)
            finally:
                c.release()
            break
        if not took:
            if not todo:
                break
            if all(Claim(R / "claims" / f"record_{L}").running() for L in todo):
                return  # the others' work; the last recorder identifies
            time.sleep(60)
    c = Claim(R / "claims" / "identify")
    if all(masks_path(model, r).exists() for r in TOP_RATES) or not c.take():
        return
    try:
        oz, n, _ = load_activations(model)
        for r, rate in TOP_RATES.items():
            save(identify(oz, n, rate), masks_path(model, r))
        summary(model)
    finally:
        c.release()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("download", "work", "summary"))
    ap.add_argument("model", nargs="?")
    a = ap.parse_args()
    download() if a.stage == "download" else (work if a.stage == "work" else summary)(a.model)


if __name__ == "__main__":
    main()
