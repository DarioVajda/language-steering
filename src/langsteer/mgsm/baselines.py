"""The baselines on cross-lingual MGSM, ReCoVeR and LAPE, and the every-layer cells of the ablation of POLS: each
tuned on the dev items of the 11 tuning pairs, then run on the test items of the 99 held-out pairs, on top of the
instruction prompt (the S question + "Answer in <T>." in S, the `instruction` arm of langsteer.mgsm.steering).
Prompts, decoding (greedy, at most 2048 new tokens), batching, split and scoring are those of mgsm.steering.

--method:
  recover   ReCoVeR (Sterz et al., 2025; recover.hooks) as published: alpha * (r_T - r_S)(j) / |(r_T - r_S)(j)| added
            to the output of every block j, at every position but the first token of the prompt (the chat template
            included) and at every generated token, with the norm restore of all their published runs. Its only
            tuned setting is alpha (their LCB runs use 1, MultiQ 2), in units of the normalised vector: BASE_ALPHAS,
            extended by EXTEND doublings of the largest alpha while the best one is the largest (the scale of the
            hidden states differs between models). ReCoVeR+ (trained) is not run.
  lape      LAPE neurons (Tang et al., 2024; lape.identify, which must have run) with CLaS-Bench's intervention
            (lape.hooks): every MLP's activation act(gate) is changed at every position (the prompt and every
            generated token): with deactivation, S's neurons are set to 0; then T's get their mean activation on T's
            text, added ("additive") or in place of their activation ("replacement"). The setting is CLaS-Bench's grid
            (lape.identify.CONFIGS): method x {activate T only, deactivate S + activate T} x neuron ratio
            {1, 3, 5}%, 12 configurations; ties go to the earlier of CONFIGS (smaller ratio, activation only,
            additive).
  every_steer, every_steer_prompt   the every-layer cells of the layers x positions ablation of POLS: our steering
            (pols.hooks), not ReCoVeR's, at every block instead of one, with everything else as in instruction_steer
            and instruction_steer_prompt: block j adds alpha * (mu_T - mu_S)(j), the raw difference (not normalised;
            no norm restore), from the start of the user message onward, and at every generated token unless
            prompt-only (every_steer_prompt). The last block is left out: its stored mean is of the hidden state
            after the final norm, not of the block's output. alpha over NEW_ALPHAS, extended upwards as for recover
            and downwards (EXTEND halvings) while the best alpha is the smallest.
The vectors of recover and the every-layer arms are the mean hidden states of the FLORES-200 dev sentences at every
layer (recover.vectors), which agree with those of mgsm.steering at its grid layers.

Stages (`work --method <m>`; claims under generations/claims/<m>/):
  vectors   (not lape) mu_L(j) for every hidden state j and the 11 languages -> generations/recover/vectors.pt
  neurons   (lape) waits for the neurons of lape.identify
  dev       one task per setting over the 11 tuning pairs -> generations/<m>/dev/<m>_<setting>.jsonl
  select    the setting with the highest mean success over the tuning pairs (ties to the smaller alpha)
            -> generations/<m>/chosen.json, dev_grid.json
  test      one task per held-out pair -> generations/<m>/test/<m>_<S>-<T>.jsonl
  analyse   against the test runs of the instruction, POLS (instruction_steer_prompt), instruction_steer and native
            (and for lape, ReCoVeR's): mean success with its 95% CI, the difference to each with its CI and the
            held-out pairs better / worse (McNemar, Holm over the 99 pairs), and the error consistency with native
            (Cohen's kappa on per-item correctness) -> results/<model>/<m>.json

Usage: python -m langsteer.run --models <model> --gpus <n> mgsm.baselines work --method <m>
       python -m langsteer.run --models <model> mgsm.baselines analyse --method <m>
"""
import argparse
import functools
import json
import sys

from langsteer import pipeline
from langsteer.judge import load, score
from langsteer.languages import LANGS
from langsteer.mgsm import HELD, KEY, TUNE, MGSM, accuracy, prompt, split
from langsteer.mgsm.steering import GEN, MODEL, RES, model

METHODS = ("recover", "lape", "every_steer", "every_steer_prompt")
BASE_ALPHAS = (0.05, 0.1, 0.2, 0.5, 1, 2, 4, 8, 16)
NEW_ALPHAS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2)  # the raw vector adds up over the blocks: smaller alphas
EXTEND = 4  # doublings (halvings) added at once when the best dev alpha is the largest (smallest) of the grid
MIN_ALPHA, MAX_ALPHA = 2 ** -20, 2 ** 20
VECTORS = GEN / "recover" / "vectors.pt"
REFS = ("instruction", "instruction_steer_prompt", "instruction_steer")  # mgsm.steering's test runs


class Method:
    def __init__(self, name):
        assert name in METHODS, name
        self.name, self.out = name, GEN / name
        self.every = name.startswith("every_")
        self.prompt_only = name == "every_steer_prompt"
        self.restore = name == "recover"
        self._dev = {}

    # ------------------------------------------------ settings
    def grid(self):
        """The settings searched on dev so far: alphas (recover, every_*) or configuration names (lape)."""
        if self.name == "lape":
            from lape.identify import CONFIGS, config_name
            return tuple(config_name(c) for c in CONFIGS)
        g = list(NEW_ALPHAS if self.every else BASE_ALPHAS)
        while all(self.dev_path(a).exists() for a in g):
            b = self.best(g)
            if b == g[-1] and g[-1] < MAX_ALPHA:
                g += [g[-1] * 2 ** k for k in range(1, EXTEND + 1)]
            elif self.every and b == g[0] and g[0] > MIN_ALPHA:
                g = [g[0] / 2 ** k for k in range(EXTEND, 0, -1)] + g
            else:
                break
        return tuple(g)

    def dev_path(self, setting):
        suffix = f"a{setting}_r1" if self.name != "lape" else setting
        return self.out / "dev" / f"{self.name}_{suffix}.jsonl"

    def dev_mean(self, setting):
        """Mean dev success of a setting over the 11 tuning pairs."""
        if setting not in self._dev:
            rows = load(self.dev_path(setting))
            keys = [KEY[p] for p in TUNE]
            by = {k: [r for r in rows if KEY[(r["src"], r["tgt"])] == k] for k in keys}
            self._dev[setting] = sum(score(by[k])["success"] for k in keys) / len(keys)
        return self._dev[setting]

    def best(self, grid):
        order = list(grid)
        tie = (lambda s: order.index(s)) if self.name == "lape" else (lambda s: s)
        return min(grid, key=lambda s: (-round(self.dev_mean(s), 9), tie(s)))

    def chosen(self):
        """The chosen setting: an alpha, or a lape.hooks.Lape configuration's (method, deactivate, ratio)."""
        c = json.loads((self.out / "chosen.json").read_text())
        return c["alpha"] if self.name != "lape" else (c["method"], c["deactivate"], c["ratio"])

    # ------------------------------------------------ generation
    def run_unit(self, M, setting, items):
        texts = [prompt("instruction", r, s, t) for r, s, t in items]
        if self.name == "lape":
            from lape.hooks import Lape, Neurons
            method, deact, ratio = setting
            steer = Neurons(Lape.load(MODEL, method, deact, ratio), [(s, t) for _, s, t in items])
            extra = dict(layer="all", method=method, deactivate=deact, ratio=ratio, prompt_only=False)
        elif self.every:  # blocks 1 .. n - 1 (1-indexed) <- hidden states 1 .. n - 1
            from pols.hooks import Steer
            mu = vectors()
            steer = Steer(tuple(range(1, len(M.blocks))),
                          [setting * (mu[t] - mu[s])[1:len(M.blocks)] for _, s, t in items], self.prompt_only)
            extra = dict(layer="every", alpha=setting, restore_norm=False, prompt_only=self.prompt_only)
        else:
            from recover.hooks import Recover
            from recover.vectors import vector
            mu = vectors()
            steer = Recover([vector(mu, s, t) for _, s, t in items], setting, restore_norm=True)
            extra = dict(layer="all", alpha=setting, restore_norm=True, prompt_only=False)
        res = M.generate(texts, steer)
        task = MGSM()
        return [dict(id=r["id"], src=s, tgt=t, lang=t, arm=self.name, **extra, answer=r["answer"],
                     pred=task.parse(out), system=None, input=x, response=out, n_tokens=k, capped=c)
                for (r, s, t), x, (out, k, c) in zip(items, texts, res)]

    def unit(self, name, path, setting, items):
        def run():
            rows = self.run_unit(model(), setting, items)
            pipeline.write_jsonl(path, rows)
            print(f"{MODEL} {name}: acc {accuracy(rows):.2f} capped {sum(r['capped'] for r in rows)} | "
                  f"{rows[0]['response'][:60]!r}", flush=True)
        return pipeline.Task(name, path, run)

    def dev_tasks(self):
        from lape.identify import CONFIGS, config_name
        configs = {config_name(c): c for c in CONFIGS}
        items = [(r, s, t) for s, t in TUNE for r in split()["dev"]]
        return [self.unit(f"dev/{self.dev_path(a).stem}", self.dev_path(a), configs.get(a, a), items)
                for a in self.grid()]

    def test_tasks(self):
        setting, test = self.chosen(), split()["test"]
        return [self.unit(f"test/{self.name}_{KEY[p]}", self.out / "test" / f"{self.name}_{KEY[p]}.jsonl", setting,
                          [(r, *p) for r in test]) for p in HELD]

    def stages(self):
        if self.name == "lape":
            from lape.identify import TOP_RATES, masks_path
            first = pipeline.Stage("neurons", lambda: [pipeline.Task("neurons", masks_path(MODEL, max(TOP_RATES)),
                                                                     None)])
        else:
            first = pipeline.Stage("vectors", lambda: [pipeline.Task("vectors", VECTORS, make_vectors)])
        return [first,
                pipeline.Stage("dev", self.dev_tasks, until=self.out / "chosen.json"),
                pipeline.Stage("select", lambda: [pipeline.Task("select", self.out / "chosen.json", self.select,
                                                                gpu=False)], gpu=False),
                pipeline.Stage("test", self.test_tasks),
                pipeline.Stage("analyse", lambda: [pipeline.Task("analyse", RES / f"{self.name}.json", self.analyse,
                                                                 gpu=False)], gpu=False)]

    # ------------------------------------------------ selection and analysis
    def select(self):
        g = self.grid()
        a = self.best(g)
        print(f"\n{self.name}: mean dev success over the tuning pairs")
        if self.name == "lape":
            from lape.identify import CONFIGS, config_name
            m, d, r = {config_name(c): c for c in CONFIGS}[a]
            chosen = dict(config=a, method=m, deactivate=d, ratio=r, mean_success=self.dev_mean(a))
            for n in g:
                print(f"  {n:28}{self.dev_mean(n):.3f}" + ("  <- chosen" if n == a else ""))
            grid = [dict(config=n, mean_success=self.dev_mean(n)) for n in g]
        else:
            edge = a in (g[0], g[-1])
            chosen = dict(alpha=a, restore_norm=self.restore, prompt_only=self.prompt_only,
                          mean_success=self.dev_mean(a), at_grid_edge=edge)
            print("".join(f"{x:>9}" for x in g))
            print("".join(f"{self.dev_mean(x):>9.3f}" for x in g))
            print(f"chosen: alpha {a} ({self.dev_mean(a):.3f})" + (" AT THE GRID EDGE" if edge else ""))
            grid = [dict(alpha=x, mean_success=self.dev_mean(x)) for x in g]
        (self.out / "dev_grid.json").write_text(json.dumps(grid, indent=1) + "\n")
        pipeline.write_json(self.out / "chosen.json", chosen)

    def analyse(self):
        import numpy as np

        from langsteer.judge import correct, success
        from langsteer.stats import N_BOOT, SEED, ci, fmt, holm, kappa, mcnemar

        arm, T = self.name, GEN / "test"
        refs = REFS + (("recover",) if arm == "lape" else ())
        rows = {}
        for p in HELD:
            k = KEY[p]
            rows["native", p] = load(T / f"native_{p[1]}.jsonl")
            for a in REFS:
                rows[a, p] = load(T / f"{a}_{k}.jsonl")
            if arm == "lape":
                rows["recover", p] = load(GEN / "recover" / "test" / f"recover_{k}.jsonl")
            rows[arm, p] = load(self.out / "test" / f"{arm}_{k}.jsonl")
        chosen = json.loads((self.out / "chosen.json").read_text())
        if arm == "lape":
            ok = all((r["method"], r["deactivate"], r["ratio"]) == (chosen["method"], chosen["deactivate"],
                                                                    chosen["ratio"]) for p in HELD for r in rows[arm, p])
        else:
            ok = all((r["alpha"], r["restore_norm"], r["prompt_only"]) == (chosen["alpha"], self.restore,
                                                                           self.prompt_only)
                     for p in HELD for r in rows[arm, p])
        assert ok, "test runs not at the chosen setting"
        ids = [r["id"] for r in rows["instruction", HELD[0]]]
        assert all([r["id"] for r in rs] == ids for rs in rows.values())
        ALL = ("native",) + refs + (arm,)
        succ = {key: np.array([success(r) for r in rs], dtype=float) for key, rs in rows.items()}
        cor = {key: np.array([correct(r) for r in rs]) for key, rs in rows.items()}
        sc = {key: score(rs) for key, rs in rows.items()}
        n = len(ids)
        boot = np.random.default_rng(SEED).integers(0, n, (N_BOOT, n))
        item_mean = lambda a: np.mean([succ[a, p] for p in HELD], axis=0)  # per item, over the held-out pairs
        out = {"held_out_pairs": [KEY[p] for p in HELD], "chosen": chosen,
               "dev_grid": json.loads((self.out / "dev_grid.json").read_text()), "n_boot": N_BOOT, "seed": SEED,
               "means": {a: {c: float(np.mean([sc[a, p][c] for p in HELD])) for c in
                             ("success", "accuracy", "in_lang", "english", "capped")}
                         | {"success_ci": ci(item_mean(a), boot)} for a in ALL},
               "comparisons": {}}
        # (arm, reference): McNemar per held-out pair on success, Holm over the 99 pairs; mean difference with its CI
        for b in refs + ("native",):
            per = {}
            for p in HELD:
                g, l, pv = mcnemar([bool(x) for x in succ[b, p]], [bool(x) for x in succ[arm, p]])
                per[KEY[p]] = dict(gained=int(g), lost=int(l), p=pv)
            for d, q in zip(per.values(), holm([d["p"] for d in per.values()])):
                d["p_holm"] = q
            cnt = lambda k, s: sum(d[k] < 0.05 and (d["gained"] - d["lost"]) * s > 0 for d in per.values())
            out["comparisons"][f"{arm}-{b}"] = dict(
                diff_ci=ci(item_mean(arm) - item_mean(b), boot),
                better_worse={k: [cnt(k, 1), cnt(k, -1)] for k in ("p", "p_holm")}, per_pair=per)
        # error consistency with native: kappa on per-item correctness, mean over the held-out pairs
        idx = np.concatenate([np.arange(n)[None], boot])
        kap = {a: np.stack([kappa(cor[a, p][idx], cor["native", p][idx]) for p in HELD], 1) for a in refs + (arm,)}
        summ = lambda x: dict(mean=float(x[0].mean()),
                              ci=[float(v) for v in np.percentile(x[1:].mean(1), [2.5, 97.5])])
        out["kappa_native"] = {a: summ(kap[a]) for a in kap}
        if arm != "lape":
            out["kappa_native_diff"] = {f"{arm}-instruction_steer_prompt": summ(kap[arm] - kap["instruction_steer_prompt"])}

        setting = chosen["config"] if arm == "lape" else f"alpha {chosen['alpha']}"
        print(f"\n{MODEL}: {len(HELD)} held-out pairs, test (n = {n} per pair); chosen on dev: {setting}")
        print(f"{'':26}{'success [95% CI]':>24}{'accuracy':>10}{'in T':>8}{'capped':>8}{'kappa native':>14}")
        for a in ALL:
            m = out["means"][a]
            kn = f"{out['kappa_native'][a]['mean']:.3f}" if a in out["kappa_native"] else ""
            print(f"{a:26}{fmt(m['success_ci']):>24}{m['accuracy']:>10.3f}{m['in_lang']:>8.3f}{m['capped']:>8.3f}"
                  f"{kn:>14}")
        print("\narm - reference: mean success difference [95% CI]; pairs better/worse, p < 0.05 (Holm)")
        for name, d in out["comparisons"].items():
            bw = d["better_worse"]
            print(f"{name:42}{fmt(d['diff_ci'], '+'):>26}   {bw['p'][0]}/{bw['p'][1]} "
                  f"({bw['p_holm'][0]}/{bw['p_holm'][1]})")
        for name, d in out.get("kappa_native_diff", {}).items():
            print(f"kappa with native, {name}: {d['mean']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]")
        pipeline.write_json(RES / f"{arm}.json", out)


@functools.cache
def vectors():
    import torch
    return torch.load(VECTORS)


def make_vectors():
    import torch

    from recover.vectors import means
    v = means(model(), LANGS)
    old = torch.load(GEN / "vectors.pt")  # mgsm.steering's, at the grid layers: must agree
    diff = max((v[L][l] - old[L][l]).abs().max().item() for L in LANGS for l in old[LANGS[0]])
    print(f"vectors: max |diff| to mgsm.steering's at the grid layers {diff:.2e}", flush=True)
    pipeline.save_torch(VECTORS, v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("work", "analyse"))
    ap.add_argument("--method", required=True, choices=METHODS)
    a = ap.parse_args()
    m = Method(a.method)
    if a.stage == "analyse":
        return m.analyse()
    sys.exit(pipeline.work(m.stages(), GEN / "claims" / a.method, prepare=model))


if __name__ == "__main__":
    main()
