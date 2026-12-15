"""The baselines on the cross-lingual LCB, ReCoVeR and LAPE, and the every-layer cells of the ablation of POLS, as on
MGSM (langsteer.mgsm.baselines), against our single-layer steering (langsteer.lcb.steering).

The protocol is the one of our steering on LCB: the LCB prompt as is (with its language instruction) is the only user
message, greedy, at most 100 new tokens; the dev split (102 prompts) for selection, the test split (197) once. The
generation is langsteer.model's (batches of at most 64 prompts).

--method:
  recover   ReCoVeR as published (recover.hooks): every block j adds alpha * u_T(j) to its output,
            u_T(j) = (mu_T - mu_en)(j) / |(mu_T - mu_en)(j)|, the mean hidden states of the 997 FLORES-200 dev
            sentences, at every position but the first token of the prompt and at every generated token, and
            rescales each block output to its unsteered norm. Its only tuned setting is alpha (their LCB runs use 1),
            over BASE_ALPHAS, extended by EXTEND doublings of the largest alpha while the best one (per language or
            shared) is the largest.
  every_steer, every_steer_prompt   our instruction + steering arms with the raw vector alpha * (mu_T - mu_en)(j) of
            our runs ("ours" in vectors.pt) added at every block j but the last (whose stored mean is after the final
            norm), from the start of the user message onward, at every generated token unless prompt-only; no
            normalisation, no norm restore. alpha over NEW_ALPHAS, extended upwards as above and downwards (EXTEND
            halvings) while the best alpha (per language or shared) is the smallest.
  lape      LAPE (lape.identify, lape.hooks) with S = en (the language of the LCB prompts): with deactivation, en's
            neurons are set to 0, then T's get their mean activation, added or in place of theirs, in every MLP at
            every position. The setting is one of CLaS-Bench's 12 configurations (lape.identify.CONFIGS); ties go to
            the earlier configuration. Its instruction rows on dev are those of the recover run, which must have run.
The selection is the rule of langsteer.lcb.select: the highest LPR among the settings whose degenerate rate is at most
the instruction's + 0.05; ties go to the lower degenerate rate, then the smaller alpha. Per language, and shared
(select_universal: mean over the languages, within the degenerate limit in every language). On test, the method at
its chosen setting (per-language and shared) is compared with the instruction and our instruction + steering arms
(all-token and prompt-only) from our test runs (generations/<T>_test*.jsonl), and for lape with ReCoVeR.

Outputs in results/<model>/generations/<method>/: vectors.pt (recover's, shared), <T>_dev.jsonl, <T>_test.jsonl
(per-language setting), <T>_test_universal.jsonl (shared setting); the analysis in results/<model>/
summary_<method>.json. The run of a model is one task (`work`), which resumes from the files that exist; rows of
other settings in a dev file are ignored.

Usage: python -m langsteer.run --models <model> ... lcb.baselines work --method <m>   (one GPU per model)
       python -m langsteer.run --models <model> lcb.baselines analyse --method <m>
"""
import argparse
import functools
import json
import sys

from langsteer import lcb, pipeline
from langsteer.languages import flores
from langsteer.lcb import MAX_EXTRA_DEGENERATE, STUDIED, mcnemar, passes, score
from langsteer.models import selected
from langsteer.stats import holm

MODEL = selected()
RESULTS = lcb.results(MODEL)
GEN = RESULTS / "generations"
VECTORS = GEN / "recover" / "vectors.pt"
METHODS = ("recover", "lape", "every_steer", "every_steer_prompt")
BASE_ALPHAS = (0.05, 0.1, 0.2, 0.5, 1, 2, 4, 8, 16)  # as on MGSM
NEW_ALPHAS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2)  # the every-layer arms, as on MGSM
EXTEND, MAX_ALPHA, MIN_ALPHA = 4, 2 ** 20, 2 ** -20
MAX_NEW, MAX_BATCH = 100, 64
OURS = {"instruction_steer": "summary.json", "instruction_steer_prompt": "summary_prompt.json"}
METRICS = ("lpr", "english", "degenerate", "thinking")

load = pipeline.load_jsonl


@functools.cache
def model():
    from langsteer.model import Model
    return Model(MODEL)


def compare(a, b):
    """Paired over prompts (same ids): McNemar on line-level passes of b against a; mean LPR difference b - a."""
    assert [r["id"] for r in a] == [r["id"] for r in b]
    n01, n10, p = mcnemar([passes(r) for r in a], [passes(r) for r in b])
    return dict(better=n01, worse=n10, p=p, diff=score(b)["lpr"] - score(a)["lpr"])


def ours(L, setting):
    """{cond: rows} of the instruction and our two arms in our original test runs."""
    orig = load(GEN / f"{L}_{setting}.jsonl")
    prompt = load(GEN / f"{L}_{setting}_prompt.jsonl")
    return {"instruction": [r for r in orig if r["cond"] == "instruction"],
            "instruction_steer": [r for r in orig if r["cond"] == "instruction_steer"],
            "instruction_steer_prompt": [r for r in prompt if r["cond"] == "instruction_steer"]}


def holm_over_languages(res, pairs):
    for pair in (f"{x}-{y}" for x, y in pairs):
        cs = [res[L]["compare"][pair] for L in STUDIED]
        for c, q in zip(cs, holm([c["p"] for c in cs])):
            c["p_holm"] = q


def report_compare(res, pairs):
    for pair in (f"{x}-{y}" for x, y in pairs):
        cs = {L: res[L]["compare"][pair] for L in STUDIED}
        sig = lambda k: (sum(c[k] < .05 and c["better"] > c["worse"] for c in cs.values()),
                         sum(c[k] < .05 and c["better"] < c["worse"] for c in cs.values()))
        print(f"  {pair:44}" + " ".join(f"{L} {c['diff']:+.2f} {c['better']}/{c['worse']}" for L, c in cs.items())
              + f"   p: {sig('p')}, Holm: {sig('p_holm')}")


def report_lpr(res, shown):
    print(f"{'':26}" + "".join(f"{L:>12}" for L in STUDIED) + f"{'mean':>8}")
    for c in shown:
        print(f"{c:26}" + "".join(f"{res[L]['scores'][c]['lpr']:>6.2f} ({res[L]['scores'][c]['degenerate']:.2f})"
                                  for L in STUDIED) + f"{res['mean_lpr'][c]:>8.3f}")


# ---------------------------------------------------------------- ReCoVeR and the every-layer arms
class Alpha:
    """recover, every_steer, every_steer_prompt: a setting is an alpha."""

    def __init__(self, arm):
        self.arm, self.out = arm, GEN / arm
        self.every = arm != "recover"
        self.prompt_only = arm == "every_steer_prompt"
        self.restore = not self.every
        self.instr = ("instruction", None, None, None)
        self._vec = None

    def vectors(self):
        """{"recover": {lang: [n_layers + 1, d]}, "ours": {lang: ...}}: the mean hidden states of FLORES-200 dev in
        each language. recover as on MGSM (Model.mean_states, positions from the padding); ours as in
        langsteer.lcb.steering (no position ids), so that the every-layer arms use the vector of our runs."""
        import torch
        if self._vec is None:
            if not VECTORS.exists():
                assert not self.every, "the every-layer arms use recover's vectors.pt"
                v = {"recover": {}, "ours": {}}
                for L in ("en",) + STUDIED:
                    texts = flores(L)
                    v["recover"][L] = model().mean_states(texts).cpu()
                    v["ours"][L] = ours_mean_states(texts).cpu()
                pipeline.save_torch(VECTORS, v)
            self._vec = torch.load(VECTORS)
        return self._vec

    def run(self, items, cond, alpha=None):
        """Rows of one condition on items (one language): the instruction, or the method at alpha."""
        M, L = model(), items[0]["lang"]
        texts = [r["prompt"] for r in items]
        if cond == self.arm and self.every:  # blocks 1 .. n - 1 <- hidden states 1 .. n - 1
            from pols.hooks import Steer
            v, n = self.vectors(), len(M.blocks)
            vec = v["ours"][L][1:n] - v["ours"]["en"][1:n]
            steer = Steer(tuple(range(1, n)), [alpha * vec] * len(texts), self.prompt_only)
        elif cond == self.arm:
            from recover.hooks import Recover
            v = self.vectors()
            steer = Recover([v["recover"][L] - v["recover"]["en"]] * len(texts), alpha, restore_norm=True)
        else:
            steer = None
        res = M.generate(texts, steer, max_new=MAX_NEW, max_batch=MAX_BATCH)
        restore_norm = self.restore if cond == self.arm else None
        rows = [dict(r, cond=cond, layer=None, alpha=alpha, restore_norm=restore_norm, response=t, n_tokens=k,
                     capped=c) for r, (t, k, c) in zip(items, res)]
        print(f"{L} {items[0]['split']} {cond} alpha={alpha} | LPR {score(rows)['lpr']:.2f} | {res[0][0][:70]!r}",
              flush=True)
        return rows

    def key(self, r):
        return r["cond"], r["alpha"], r["restore_norm"], r["layer"]

    def rkey(self, alpha):
        return self.arm, alpha, self.restore, None

    def dev_scores(self, rows):
        """{key: scores} of the instruction and the method in a dev file; other rows are ignored."""
        g = {}
        for r in rows:
            if self.key(r) == self.instr or (r["cond"] == self.arm and r["restore_norm"] is self.restore):
                g.setdefault(self.key(r), []).append(r)
        return {k: score(v) for k, v in g.items()}

    def select(self, scores_by_lang, grid):
        """The alpha of grid shared by the languages {lang: dev scores} (one language: per-language)."""
        S = list(scores_by_lang.values())
        mean = lambda k, m: sum(s[k][m] for s in S) / len(S)
        within = lambda k: all(s[k]["degenerate"] <= s[self.instr]["degenerate"] + MAX_EXTRA_DEGENERATE for s in S)
        keys = [self.rkey(a) for a in grid]
        ok = [k for k in keys if within(k)] or [min(keys, key=lambda k: mean(k, "degenerate"))]
        return min(ok, key=lambda k: (-round(mean(k, "lpr"), 9), round(mean(k, "degenerate"), 9), k[1]))[1]

    def load_dev(self):
        return {L: self.dev_scores(load(self.out / f"{L}_dev.jsonl")) for L in STUDIED
                if (self.out / f"{L}_dev.jsonl").exists()}

    def grid(self, dev):
        """The alpha grid so far: extended while every language has every alpha of it on dev and the best alpha of
        a language, or the shared one, is at the edge."""
        g = list(NEW_ALPHAS if self.every else BASE_ALPHAS)
        while set(dev) == set(STUDIED) and all(self.rkey(a) in dev[L] for L in STUDIED for a in g):
            best = [self.select({L: dev[L]}, g) for L in STUDIED] + [self.select(dev, g)]
            if g[-1] < MAX_ALPHA and g[-1] in best:
                g += [g[-1] * 2 ** k for k in range(1, EXTEND + 1)]
            elif self.every and g[0] > MIN_ALPHA and g[0] in best:
                g = [g[0] / 2 ** k for k in range(EXTEND, 0, -1)] + g
            else:
                break
        return tuple(g)

    def generate(self):
        while True:  # dev, until every language has every alpha of the grid
            dev = self.load_dev()
            grid = self.grid(dev)
            todo = [L for L in STUDIED if L not in dev or any(self.rkey(a) not in dev[L] for a in grid)]
            if not todo:
                break
            for L in todo:
                f = self.out / f"{L}_dev.jsonl"
                items = [dict(r, split="dev") for r in lcb.load("dev", [L])]
                rows = load(f) if f.exists() else []
                have = self.dev_scores(rows)
                if self.instr not in have:
                    rows += self.run(items, "instruction")
                for a in grid:
                    if self.rkey(a) not in have:
                        rows += self.run(items, self.arm, a)
                pipeline.write_jsonl(f, rows)
        shared = self.select(dev, grid)
        print(f"alpha grid {grid}; shared alpha {shared}", flush=True)
        for setting in ("test", "test_universal"):
            for L in STUDIED:
                f = self.out / f"{L}_{setting}.jsonl"
                if not f.exists():
                    a = self.select({L: dev[L]}, grid) if setting == "test" else shared
                    pipeline.write_jsonl(f, self.run([dict(r, split="test") for r in lcb.load("test", [L])],
                                                     self.arm, a))

    def analyse(self):
        arm = self.arm
        pairs = ((arm, "instruction"), ("instruction_steer", "instruction"),
                 ("instruction_steer_prompt", "instruction"), (arm, "instruction_steer"),
                 (arm, "instruction_steer_prompt"))
        shown = ("instruction", arm, "instruction_steer", "instruction_steer_prompt")
        dev = self.load_dev()
        grid = self.grid(dev)
        shared = self.select(dev, grid)
        edge = lambda a: a == grid[-1] or (self.every and a == grid[0])
        out = {"arm": arm, "alphas": grid, "shared": dict(alpha=shared, at_grid_edge=edge(shared))}
        for setting in ("test", "test_universal"):
            res = out[setting] = {}
            for L in STUDIED:
                a = self.select({L: dev[L]}, grid) if setting == "test" else shared
                rec = load(self.out / f"{L}_{setting}.jsonl")
                assert all((r["cond"], r["alpha"], r["restore_norm"]) == (arm, a, self.restore) for r in rec), \
                    (L, setting)
                by = {arm: rec, **ours(L, setting)}
                d = res[L] = {"scores": {c: score(v) for c, v in by.items()},
                              "settings": {c: {k: v[0].get(k) for k in ("layer", "alpha", "restore_norm")}
                                           for c, v in by.items() if c != "instruction"},
                              "compare": {f"{x}-{y}": compare(by[y], by[x]) for x, y in pairs}}
                if setting == "test":
                    d["dev_grid"] = [dict(alpha=x, **{m: dev[L][self.rkey(x)][m] for m in METRICS}) for x in grid]
                    d["dev_instruction"] = {m: dev[L][self.instr][m] for m in METRICS}
                    d["chosen"] = dict(alpha=a, at_grid_edge=edge(a))
            holm_over_languages(res, pairs)
            res["mean_lpr"] = {c: sum(res[L]["scores"][c]["lpr"] for L in STUDIED) / len(STUDIED) for c in shown}
        pipeline.write_json(RESULTS / f"summary_{arm}.json", out)
        print(f"\n{MODEL}: {arm} on LCB (test, 197 prompts per language); alpha grid {out['alphas']}, "
              f"shared alpha {out['shared']}")
        for setting in ("test", "test_universal"):
            res = out[setting]
            print(f"\n== {'per-language alpha' if setting == 'test' else 'shared alpha'}: LPR (degenerate)")
            report_lpr(res, shown)
            print(f"{'  ' + arm + ' alpha':26}" + "".join(f"{res[L]['settings'][arm]['alpha']:>12}" for L in STUDIED))
            print("a - b: LPR difference, prompts better/worse, languages significant better/worse (p < .05; Holm)")
            report_compare(res, pairs)

    def stages(self):
        T = pipeline.Task
        return [pipeline.Stage("run", lambda: [T("run", RESULTS / f"summary_{self.arm}.json",
                                                 lambda: (self.generate(), self.analyse()))])]


def ours_mean_states(texts, bs=50):
    """langsteer.lcb.steering's HFModel.mean_states (our LCB runs: no position ids), on langsteer.model's model."""
    import torch
    M = model()
    acc = torch.zeros(len(M.blocks) + 1, M.model.config.get_text_config().hidden_size, device="cuda")
    with torch.inference_mode():
        for i in range(0, len(texts), bs):
            b = M.tok(texts[i:i + bs], return_tensors="pt", padding=True).to("cuda")
            hs = M.model(**b, output_hidden_states=True).hidden_states
            m = b.attention_mask.clone()
            m[torch.arange(m.shape[0]), m.argmax(1)] = 0
            m = m.unsqueeze(-1).float()
            for l, h in enumerate(hs):
                acc[l] += ((h.float() * m).sum(1) / m.sum(1)).sum(0)
    return acc / len(texts)


# ---------------------------------------------------------------- LAPE
class Neurons:
    """lape: a setting is a configuration name of lape.identify.CONFIGS."""

    arm = "lape"

    def __init__(self):
        from lape.identify import CONFIGS, config_name
        self.configs = {config_name(c): c for c in CONFIGS}
        self.names = list(self.configs)
        self.out, self.rec = GEN / "lape", GEN / "recover"
        self.instr = ("instruction", None, None, None)

    def run(self, items, name):
        from lape.hooks import Lape
        from lape.hooks import Neurons as Intervention
        L = items[0]["lang"]
        m, d, r = self.configs[name]
        res = model().generate([x["prompt"] for x in items], Intervention(Lape.load(MODEL, m, d, r),
                                                                          [("en", L)] * len(items)),
                               max_new=MAX_NEW, max_batch=MAX_BATCH)
        rows = [dict(x, cond="lape", config=name, method=m, deactivate=d, ratio=r, response=t, n_tokens=k, capped=c)
                for x, (t, k, c) in zip(items, res)]
        print(f"{L} {items[0]['split']} {name} | LPR {score(rows)['lpr']:.2f} | {res[0][0][:70]!r}", flush=True)
        return rows

    def dev_scores(self, L):
        """{config or the instruction's key: dev scores} of language L."""
        out = {self.instr: score([r for r in load(self.rec / f"{L}_dev.jsonl") if tuple(
            (r["cond"], r["alpha"], r["restore_norm"], r["layer"])) == self.instr])}
        g = {}
        for r in load(self.out / f"{L}_dev.jsonl"):
            g.setdefault(r["config"], []).append(r)
        return out | {k: score(v) for k, v in g.items()}

    def select(self, scores_by_lang):
        """The configuration shared by the languages {lang: dev scores} (one language: per-language)."""
        S = list(scores_by_lang.values())
        mean = lambda k, m: sum(s[k][m] for s in S) / len(S)
        within = lambda k: all(s[k]["degenerate"] <= s[self.instr]["degenerate"] + MAX_EXTRA_DEGENERATE for s in S)
        ok = [k for k in self.names if within(k)] or [min(self.names, key=lambda k: mean(k, "degenerate"))]
        return min(ok, key=lambda k: (-round(mean(k, "lpr"), 9), round(mean(k, "degenerate"), 9),
                                      self.names.index(k)))

    def generate(self):
        for L in STUDIED:
            f = self.out / f"{L}_dev.jsonl"
            rows = load(f) if f.exists() else []
            have = {r["config"] for r in rows}
            if set(self.names) - have:
                items = [dict(r, split="dev") for r in lcb.load("dev", [L])]
                for n in self.names:
                    if n not in have:
                        rows += self.run(items, n)
                pipeline.write_jsonl(f, rows)
        dev = {L: self.dev_scores(L) for L in STUDIED}
        shared = self.select(dev)
        print(f"shared configuration {shared}", flush=True)
        for setting in ("test", "test_universal"):
            for L in STUDIED:
                f = self.out / f"{L}_{setting}.jsonl"
                if not f.exists():
                    n = self.select({L: dev[L]}) if setting == "test" else shared
                    pipeline.write_jsonl(f, self.run([dict(r, split="test") for r in lcb.load("test", [L])], n))

    def analyse(self):
        pairs = (("lape", "instruction"), ("lape", "instruction_steer"), ("lape", "instruction_steer_prompt"),
                 ("lape", "recover"))
        shown = ("instruction", "lape", "recover", "instruction_steer", "instruction_steer_prompt")
        dev = {L: self.dev_scores(L) for L in STUDIED}
        shared = self.select(dev)
        out = {"arm": "lape", "configs": self.names, "shared": shared}
        for setting in ("test", "test_universal"):
            res = out[setting] = {}
            for L in STUDIED:
                n = self.select({L: dev[L]}) if setting == "test" else shared
                lape = load(self.out / f"{L}_{setting}.jsonl")
                assert all((r["cond"], r["config"]) == ("lape", n) for r in lape), (L, setting)
                by = {"lape": lape, **ours(L, setting), "recover": load(self.rec / f"{L}_{setting}.jsonl")}
                by = {k: by[k] for k in ("lape", "instruction", "instruction_steer", "instruction_steer_prompt",
                                         "recover")}
                d = res[L] = {"scores": {c: score(v) for c, v in by.items()}, "config": n,
                              "compare": {f"{x}-{y}": compare(by[y], by[x]) for x, y in pairs}}
                if setting == "test":
                    d["dev_grid"] = [dict(config=k, **{m: dev[L][k][m] for m in METRICS}) for k in self.names]
                    d["dev_instruction"] = {m: dev[L][self.instr][m] for m in METRICS}
            holm_over_languages(res, pairs)
            res["mean_lpr"] = {c: sum(res[L]["scores"][c]["lpr"] for L in STUDIED) / len(STUDIED) for c in shown}
        (RESULTS / "summary_lape.json").write_text(json.dumps(out, indent=1) + "\n")
        print(f"\n{MODEL}: lape on LCB (test, 197 prompts per language); shared configuration {shared}")
        for setting in ("test", "test_universal"):
            res = out[setting]
            print(f"\n== {'per-language configuration' if setting == 'test' else 'shared configuration'}: "
                  f"LPR (degenerate)")
            report_lpr(res, shown)
            print(f"{'  configuration':26}" + "".join(f"{res[L]['config']:>24}" for L in STUDIED))
            report_compare(res, pairs)

    def stages(self):
        from lape.identify import TOP_RATES, masks_path
        T = pipeline.Task
        return [pipeline.Stage("wait", lambda: [T("neurons", masks_path(MODEL, max(TOP_RATES)), None),
                                                T("recover", RESULTS / "summary_recover.json", None)]),
                pipeline.Stage("run", lambda: [T("run", RESULTS / "summary_lape.json",
                                                 lambda: (self.generate(), self.analyse()))])]


def method(name):
    return Neurons() if name == "lape" else Alpha(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("work", "analyse"))
    ap.add_argument("--method", required=True, choices=METHODS)
    a = ap.parse_args()
    m = method(a.method)
    if a.stage == "analyse":
        return m.analyse()
    sys.exit(pipeline.work(m.stages(), GEN / "claims" / a.method, prepare=model))


if __name__ == "__main__":
    main()
