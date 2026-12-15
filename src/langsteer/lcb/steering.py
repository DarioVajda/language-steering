"""Instruction vs language steering on the cross-lingual Language Confusion Benchmark (langsteer.lcb).

Conditions (the benchmark prompt is the only user message; greedy, at most 100 new tokens as in the benchmark):
  instruction        the prompt as is (English request + "Write in <T>." or similar)
  steer              the prompt with its language instruction removed, + alpha * v_(en->T)(l)
  instruction_steer  the prompt as is, + alpha * v_(en->T)(l)
v_(en->T)(l) = mu_T(l) - mu_en(l), the mean output of block l over the tokens of the 997 FLORES-200 dev sentences in
T and in English, without the first (the attention sink). The vector is added at every position from the start of
the user message onward and at every generated token (pols.hooks.Steer); in the prompt-only mode (the files with the
suffix _prompt), to the prompt only, so generated tokens are not steered (POLS), and the alpha grid then extends to
6, since the vector is applied once.

These runs generate with Hugging Face's generate (HFModel: its default attention, length-sorted batches of at most
MAX_BATCH prompts and TOKEN_BUDGET padded prompt tokens, position ids from the attention mask), the code the paper's
LCB results come from; the baselines on LCB (langsteer.lcb.baselines) use langsteer.model, with the same prompts.

Stages (`work`; each task is skipped if its output exists):
  runs       the pilot: the instruction for all 14 languages on dev -> generations/pilot_dev.jsonl, the run used to
             choose the six languages (STUDIED); and per studied language and mode (all-token, prompt-only):
             1. dev: instruction, and both steering conditions over the grid layer x alpha -> <T>_dev[_prompt].jsonl
             2. per steering condition, the dev setting chosen by langsteer.lcb.select
             3. test: instruction and both steering conditions at their chosen settings -> <T>_test[_prompt].jsonl
  universal  per language and mode, test at the setting shared by all languages (langsteer.lcb.select_universal),
             with its own instruction run -> <T>_test_universal[_prompt].jsonl
  summary    the pilot -> results/<model>/summary_pilot.json; per mode, the test comparison with the instruction
             (McNemar on line-level passes; p_holm over the languages, per condition and setting)
             -> results/<model>/summary.json, summary_prompt.json
Each configuration is generated as one call over all of its prompts in length-sorted batches with a fixed token
budget, so a run is deterministic.

Usage: python -m langsteer.run --models <model> --gpus <n> lcb.steering work
       python -m langsteer.run --models <model> lcb.steering summary
"""
import argparse
import functools
import json
import sys

import torch

from langsteer import lcb, pipeline
from langsteer.languages import flores
from langsteer.lcb import STUDIED, configs, dev_scores, mcnemar, passes, rates, score, select, select_universal
from langsteer.models import MODELS, selected
from langsteer.stats import holm

MODEL = selected()
RESULTS = lcb.results(MODEL)
GEN = RESULTS / "generations"
MAX_NEW = 100
MAX_BATCH, TOKEN_BUDGET = 64, 96_000  # prompts per batch, padded prompt tokens per batch
LAYERS, ALPHAS = MODELS[MODEL]["layers"], (0.25, 0.5, 1, 2, 3)
ALPHAS_PROMPT = ALPHAS + (4, 6)
MODES = {"": False, "_prompt": True}  # file suffix -> prompt-only


class HFModel:
    """The model with Hugging Face's generate (see the module docstring)."""

    def __init__(self):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        name = MODELS[MODEL]["hf"]
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.pad_token, self.tok.padding_side = self.tok.eos_token, "left"
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()
        self.decoder = self.model.get_decoder()  # the text decoder (Gemma 3 wraps it in an image-text model)
        self.blocks = self.decoder.layers

    @torch.no_grad()
    def mean_states(self, texts, bs=50):
        """[n_layers + 1, d]: mean over tokens of each layer's output, then over texts. The first token (the
        attention sink: Llama's and Gemma's BOS; Qwen3 adds no BOS, so the first word) is excluded."""
        acc = torch.zeros(len(self.blocks) + 1, self.model.config.get_text_config().hidden_size, device="cuda")
        for i in range(0, len(texts), bs):
            b = self.tok(texts[i:i + bs], return_tensors="pt", padding=True).to("cuda")
            hs = self.model(**b, output_hidden_states=True).hidden_states
            m = b.attention_mask.clone()
            m[torch.arange(m.shape[0]), m.argmax(1)] = 0  # the first real token (the sink)
            m = m.unsqueeze(-1).float()
            for l, h in enumerate(hs):
                acc[l] += ((h.float() * m).sum(1) / m.sum(1)).sum(0)
        return acc / len(texts)

    @torch.no_grad()
    def generate(self, texts, steer=None):
        """Greedy chat responses, with an intervention steer (pols.hooks.Steer) or None. Qwen3's thinking is off."""
        from torch.nn.attention import SDPBackend, sdpa_kernel

        from langsteer.model import Span, chat
        tok = self.tok
        ps = chat(tok, texts)
        ids = [tok(p, add_special_tokens=False).input_ids for p in ps]
        pre = [len(tok(p[:p.index(t)], add_special_tokens=False).input_ids) for p, t in zip(ps, texts)]
        order = sorted(range(len(texts)), key=lambda i: (len(ids[i]), i))
        out = [None] * len(texts)
        i = 0
        while i < len(order):
            j = i + 1
            while j < len(order) and j - i < MAX_BATCH and (j - i + 1) * len(ids[order[j]]) <= TOKEN_BUDGET:
                j += 1
            batch = order[i:j]
            n = max(len(ids[k]) for k in batch)
            x = torch.tensor([[tok.pad_token_id] * (n - len(ids[k])) + ids[k] for k in batch], device="cuda")
            m = torch.tensor([[0] * (n - len(ids[k])) + [1] * len(ids[k]) for k in batch], device="cuda")
            span = Span(start=torch.tensor([n - len(ids[k]) + pre[k] for k in batch], device="cuda")[:, None],
                        first=None, stop=torch.full((len(batch), 1), n, device="cuda"))
            handles = steer.hooks(self, {"vec": steer.rows(batch)}, span) if steer else []
            try:
                with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                    g = self.model.generate(input_ids=x, attention_mask=m, max_new_tokens=MAX_NEW, do_sample=False,
                                            temperature=None, top_p=None, top_k=None, pad_token_id=tok.eos_token_id)
            finally:
                for h_ in handles:
                    h_.remove()
            for k, row in zip(batch, g):
                out[k] = tok.decode(row[n:], skip_special_tokens=True)
            i = j
        return out


@functools.cache
def model():
    return HFModel()


def run(M, items, cond, vecs=None, layer=None, alpha=None, prompt_only=False):
    from pols.hooks import Steer
    texts = [lcb.strip_instruction(r["prompt"], r["lang"]) if cond == "steer" else r["prompt"] for r in items]
    steer = Steer(layer, [alpha * vecs[layer]] * len(texts), prompt_only) if layer else None
    resps = M.generate(texts, steer)
    rows = [dict(r, cond=cond, layer=layer, alpha=alpha, prompt_only=prompt_only, input=t, response=s)
            for r, t, s in zip(items, texts, resps)]
    print(f"{items[0]['lang']} {items[0]['split']} {cond} layer={layer} alpha={alpha} prompt_only={prompt_only} | "
          f"LPR {rates([lcb.judge(r['response'], r['lang']) for r in rows], items[0]['lang'])['lpr']:.2f} | "
          f"{resps[0][:80]!r}", flush=True)
    return rows


def vectors(M, L):
    mu_en, mu_t = M.mean_states(flores("en")), M.mean_states(flores(L))
    return {l: mu_t[l] - mu_en[l] for l in LAYERS}


def pilot_run():
    items = [dict(r, split="dev") for r in lcb.load("dev")]
    pipeline.write_jsonl(GEN / "pilot_dev.jsonl", run(model(), items, "instruction"))


def language_run(L, sfx):
    """Dev (reused if it exists), the selection, and test, for one language and mode."""
    M, po = model(), MODES[sfx]
    vecs = vectors(M, L)
    dev = [dict(r, split="dev") for r in lcb.load("dev", [L])]
    test = [dict(r, split="test") for r in lcb.load("test", [L])]
    if (GEN / f"{L}_dev{sfx}.jsonl").exists():  # a finished dev grid is reused (e.g. after a failed test stage)
        rows = pipeline.load_jsonl(GEN / f"{L}_dev{sfx}.jsonl")
    else:
        rows = run(M, dev, "instruction")
        for cond in ("steer", "instruction_steer"):
            for layer in LAYERS:
                for a in ALPHAS_PROMPT if po else ALPHAS:
                    rows += run(M, dev, cond, vecs, layer, a, po)
        pipeline.write_jsonl(GEN / f"{L}_dev{sfx}.jsonl", rows)
    chosen = select(dev_scores(rows))
    print("chosen on dev:", chosen, flush=True)
    rows = run(M, test, "instruction")
    for cond, (layer, a) in chosen.items():
        rows += run(M, test, cond, vecs, layer, a, po)
    pipeline.write_jsonl(GEN / f"{L}_test{sfx}.jsonl", rows)


def universal_run(L, sfx):
    """Test at the setting shared by all languages (their dev grids must exist), with its own instruction run."""
    M, po = model(), MODES[sfx]
    vecs = vectors(M, L)
    test = [dict(r, split="test") for r in lcb.load("test", [L])]
    chosen = select_universal({l: dev_scores(pipeline.load_jsonl(GEN / f"{l}_dev{sfx}.jsonl")) for l in STUDIED})
    print("universal setting:", chosen, flush=True)
    rows = run(M, test, "instruction")
    for cond, (layer, a) in chosen.items():
        rows += run(M, test, cond, vecs, layer, a, po)
    pipeline.write_jsonl(GEN / f"{L}_test_universal{sfx}.jsonl", rows)


def stages():
    T = pipeline.Task
    runs = [T("pilot", GEN / "pilot_dev.jsonl", pilot_run)]
    runs += [T(f"{L}{sfx}", GEN / f"{L}_test{sfx}.jsonl", functools.partial(language_run, L, sfx))
             for L in STUDIED for sfx in MODES]
    universal = [T(f"{L}_universal{sfx}", GEN / f"{L}_test_universal{sfx}.jsonl",
                   functools.partial(universal_run, L, sfx)) for L in STUDIED for sfx in MODES]
    summaries = [T("summary_pilot", RESULTS / "summary_pilot.json", pilot, gpu=False)]
    summaries += [T(f"summary{sfx}", RESULTS / f"summary{sfx}.json", functools.partial(summary, sfx), gpu=False)
                  for sfx in MODES]
    return [pipeline.Stage("runs", lambda: runs), pipeline.Stage("universal", lambda: universal),
            pipeline.Stage("summary", lambda: summaries, gpu=False)]


# ---------------------------------------------------------------- summaries
def pilot():
    rows = pipeline.load_jsonl(GEN / "pilot_dev.jsonl")
    out = {}
    print("instruction, dev: LPR overall and per source, WPR for non-Latin scripts, English fallback, degenerate")
    print(f"{'':4}{'LPR':>6}" + "".join(f"{s:>17}" for s in lcb.SOURCES) + f"{'WPR':>6}{'Eng':>6}{'degen':>7}")
    for L in lcb.LANGS:
        d = out[L] = score([r for r in rows if r["lang"] == L])
        wpr = f"{d['wpr']:.2f}" if "wpr" in d else "-"
        print(f"{L:4}{d['lpr']:>6.2f}" + "".join(f"{d['lpr_by_source'][s]:>17.2f}" for s in lcb.SOURCES)
              + f"{wpr:>6}{d['english']:>6.2f}{d['degenerate']:>7.2f}")
    (RESULTS / "summary_pilot.json").write_text(json.dumps(out, indent=1) + "\n")


def compare(test, title):
    """Score the test conditions {(cond, layer, alpha): rows} of one language and test each against the instruction."""
    out = {}
    base = test[("instruction", None, None)]
    print(f"\n== {title}  (test, n = {len(base)})")
    print(f"{'':19}{'LPR':>6}{'complex':>9}{'WPR':>6}{'English':>9}{'degen':>7}   vs instruction (McNemar)")
    for k, rows in sorted(test.items(), key=lambda kv: ["instruction", "steer", "instruction_steer"].index(kv[0][0])):
        d = out[k[0]] = score(rows)
        cmp = ""
        if k[0] != "instruction":
            assert [r["id"] for r in rows] == [r["id"] for r in base]
            n01, n10, p = mcnemar([passes(r) for r in base], [passes(r) for r in rows])
            d.update(layer=k[1], alpha=k[2], gained=n01, lost=n10, p=p)
            cmp = f"   +{n01} / -{n10}, p = {p:.3f}   (layer {k[1]}, alpha {k[2]})"
        wpr = f"{d['wpr']:.2f}" if "wpr" in d else "-"
        print(f"{k[0]:19}{d['lpr']:>6.2f}{d['lpr_by_source']['complex_prompts']:>9.2f}{wpr:>6}"
              f"{d['english']:>9.2f}{d['degenerate']:>7.2f}{cmp}")
    return out


def summary(sfx):
    langs = sorted(f.name.split("_")[0] for f in GEN.glob(f"*_test{sfx}.jsonl"))
    dev = {L: dev_scores(pipeline.load_jsonl(GEN / f"{L}_dev{sfx}.jsonl")) for L in langs}
    universal = select_universal(dev)
    print("universal setting:", universal)
    out = {}
    for L in langs:
        res = out[L] = {"chosen": {c: dict(layer=l, alpha=a) for c, (l, a) in select(dev[L]).items()},
                        "dev_grid": [dict(cond=k[0], layer=k[1], alpha=k[2],
                                          **{m: v[m] for m in ("lpr", "english", "degenerate", "thinking")})
                                     for k, v in dev[L].items()]}
        res["test"] = compare(configs(pipeline.load_jsonl(GEN / f"{L}_test{sfx}.jsonl")), L)
        if (GEN / f"{L}_test_universal{sfx}.jsonl").exists():
            res["test_universal"] = compare(configs(pipeline.load_jsonl(GEN / f"{L}_test_universal{sfx}.jsonl")),
                                            f"{L}, universal setting")
    print("\n== languages better / worse than the instruction (p < 0.05; Holm over the languages)")
    for setting in ("test", "test_universal"):
        ls = [L for L in langs if setting in out[L]]
        for cond in ("steer", "instruction_steer"):
            ds = [out[L][setting][cond] for L in ls]
            for d, q in zip(ds, holm([d["p"] for d in ds])):
                d["p_holm"] = q
            sig = {k: ", ".join(f"{L}{'+' if d['gained'] > d['lost'] else '-'}" for L, d in zip(ls, ds) if d[k] < 0.05)
                   for k in ("p", "p_holm")}
            print(f"{setting:15}{cond:18}  p: {sig['p'] or '-':24}  Holm: {sig['p_holm'] or '-'}")
    (RESULTS / f"summary{sfx}.json").write_text(json.dumps(out, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("work", "summary"))
    a = ap.parse_args()
    if a.stage == "work":
        sys.exit(pipeline.work(stages(), GEN / "claims" / "steering", prepare=model))
    pilot()
    for sfx in MODES:
        summary(sfx)


if __name__ == "__main__":
    main()
