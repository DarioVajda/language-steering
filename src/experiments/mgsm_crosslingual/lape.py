"""LAPE language-specific neurons (Tang et al., ACL 2024) as a baseline on cross-lingual MGSM, with the identification
and the intervention of CLaS-Bench (Gurgurov et al., 2026), reimplemented in ../lape/neurons.py and
Model.generate(lape=...) (../mgsm_steering/generate.py; checked against their code by ../lape/check.py).

The neurons of each language are those of ../lape/neurons.py (one set per model over 14 languages, from Wikipedia).
For a pair (S, T), on the instruction prompt (the S question + "Answer in <T>." in S, the `instruction` arm, as
ReCoVeR in recover.py), every MLP's activation act(gate) is changed at every position (the prompt with its chat template
and every generated token): with deactivation, S's neurons are set to 0; then T's get their mean activation on T's
text, added ("additive") or in place of their activation ("replacement"). The setting is CLaS-Bench's grid
(neurons.CONFIGS): method x {activate T only, deactivate S + activate T} x neuron ratio {1, 3, 5}%, 12 configurations,
chosen on the dev items of the 11 tuning pairs by the rule of analyse_pairs.py (highest mean success; ties to the
earlier configuration of CONFIGS: smaller ratio, activation only, additive), then run on the test items of the 99
held-out pairs. Prompts, decoding (greedy, at most 2048 new tokens), batching, split and scoring are those of
generate_pairs.py.

Tasks per model, shared by any number of workers through claim files (results/<model>/generations/claims/lape/), in
order, once the neurons exist (../lape/neurons.py work):
  dev       one unit per configuration over the 11 tuning pairs -> generations/lape/dev/lape_<config>.jsonl
  select    -> generations/lape/chosen.json, dev_grid.json
  test      one unit per held-out pair -> generations/lape/test/lape_<S>-<T>.jsonl
  analyse   against the existing test runs of the instruction, our arms, ReCoVeR and native -> results/<model>/lape.json

Usage: XL_MODEL=<model> python lape.py work [--main]   (../lape/run.sh runs every benchmark over all models)
       XL_MODEL=<model> python lape.py analyse
`work` exits 0 if the model has nothing left (with --main: only once its analysis exists), 2 if it did some work, 3 if
work is pending on other workers (or on the neurons).
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mgsm_steering"))
sys.path.insert(0, str(HERE.parent / "lape"))
import neurons  # noqa: E402
from generate_pairs import GEN, KEY, MODEL, MODELS, PAIRS, RES, TUNE, Model, prompt, split  # noqa: E402
from recover import Claim, status, write_rows  # noqa: E402
from tasks import MGSM  # noqa: E402

ARM = "lape"
HELD = tuple(p for p in PAIRS if p not in TUNE)
OUT = GEN / ARM
CLAIMS = GEN / "claims" / ARM
REFS = ("instruction", "instruction_steer_prompt", "instruction_steer")  # generate_pairs.py's test runs
CONFIGS = {neurons.config_name(c): c for c in neurons.CONFIGS}


def ready():
    return all(neurons.masks_path(MODEL, r).exists() for r in neurons.TOP_RATES)


def dev_units():
    items = [(r, s, t) for s, t in TUNE for r in split()["dev"]]
    return {f"{ARM}_{n}": (c, items) for n, c in CONFIGS.items()}


def test_units():
    ch = json.loads((OUT / "chosen.json").read_text())
    c = (ch["method"], ch["deactivate"], ch["ratio"])
    test = split()["test"]
    return {f"{ARM}_{KEY[p]}": (c, [(r, *p) for r in test]) for p in HELD}


def run_unit(M, cfg, items):
    method, deact, ratio = cfg
    texts = [prompt("instruction", r, s, t) for r, s, t in items]
    res = M.generate(texts, vecs=[(s, t) for _, s, t in items], lape=neurons.Lape.load(MODEL, method, deact, ratio))
    task = MGSM()
    return [dict(id=r["id"], src=s, tgt=t, lang=t, arm=ARM, layer="all", method=method, deactivate=deact,
                 ratio=ratio, prompt_only=False, answer=r["answer"], pred=task.parse(out), system=None, input=x,
                 response=out, n_tokens=k, capped=c)
            for (r, s, t), x, (out, k, c) in zip(items, texts, res)]


def tasks():
    """[(task, output path, claim path)] that can run now, the number still running, and whether the model is done."""
    seq = [(f"dev/{n}", OUT / "dev" / f"{n}.jsonl") for n in dev_units()]
    if all(o.exists() for _, o in seq):
        seq.append(("select", OUT / "chosen.json"))
        if (OUT / "chosen.json").exists():
            seq += [(f"test/{n}", OUT / "test" / f"{n}.jsonl") for n in test_units()]
            if all((OUT / "test" / f"{n}.jsonl").exists() for n in test_units()):
                seq.append(("analyse", RES / f"{ARM}.json"))
    st = [(t, o, CLAIMS / t.replace("/", "_"), status(o, CLAIMS / t.replace("/", "_"))) for t, o in seq]
    free = [(t, o, c) for t, o, c, s in st if s == "free"]
    running = sum(s == "running" for *_, s in st)
    done = seq[-1][0] == "analyse" and st[-1][3] == "done"
    return free, running, done


def work(main):
    if not ready():
        return 3
    M, did = None, False
    while True:
        free, running, done = tasks()
        if not free:
            break
        t, out, cpath = free[0]
        c = Claim(cpath)
        if t.startswith(("dev/", "test/")) and M is None:
            M = Model(MODELS[MODEL]["hf"])
        if not c.take():
            time.sleep(1)
            continue
        try:
            if t == "select":
                select()
            elif t == "analyse":
                analyse()
            else:
                stage, name = t.split("/")
                cfg, items = (dev_units() if stage == "dev" else test_units())[name]
                t0 = time.time()
                rows = run_unit(M, cfg, items)
                write_rows(out, rows)
                acc = sum(r["pred"] is not None and abs(r["pred"] - r["answer"]) < 1e-6 for r in rows) / len(rows)
                print(f"{MODEL} {t}: acc {acc:.2f} capped {sum(r['capped'] for r in rows)} "
                      f"({time.time() - t0:.0f} s) | {rows[0]['response'][:60]!r}", flush=True)
            did = True
        finally:
            c.release()
    if did:
        return 2
    free, running, done = tasks()
    if done:
        return 0
    if not main and not free and (OUT / "chosen.json").exists():
        return 0
    return 3


_dev_means = {}


def dev_mean(name):
    """Mean dev success of a configuration over the 11 tuning pairs."""
    if name not in _dev_means:
        from analyse import load, score  # noqa: E402  (../mgsm_steering/analyse.py; loads fastText)
        rows = load(OUT / "dev" / f"{ARM}_{name}.jsonl")
        keys = [KEY[p] for p in TUNE]
        by = {k: [r for r in rows if KEY[(r["src"], r["tgt"])] == k] for k in keys}
        _dev_means[name] = sum(score(by[k])["success"] for k in keys) / len(keys)
    return _dev_means[name]


def select():
    names = list(CONFIGS)
    best = min(names, key=lambda n: (-round(dev_mean(n), 9), names.index(n)))
    m, d, r = CONFIGS[best]
    chosen = dict(config=best, method=m, deactivate=d, ratio=r, mean_success=dev_mean(best))
    print(f"\n{ARM}: mean dev success over the tuning pairs")
    for n in names:
        print(f"  {n:28}{dev_mean(n):.3f}" + ("  <- chosen" if n == best else ""))
    (OUT / "dev_grid.json").write_text(json.dumps([dict(config=n, mean_success=dev_mean(n)) for n in names], indent=1)
                                       + "\n")
    tmp = OUT / ".chosen.json.tmp"
    tmp.write_text(json.dumps(chosen, indent=1) + "\n")
    tmp.rename(OUT / "chosen.json")


def analyse():
    """As recover.py's analysis, with ReCoVeR among the references."""
    import numpy as np
    from agreement import kappa  # noqa: E402
    from analyse import correct, holm, load, mcnemar, score, success  # noqa: E402
    from native_tests import N_BOOT, SEED, ci, fmt  # noqa: E402

    T = GEN / "test"
    refs = REFS + ("recover",)
    rows = {}
    for p in HELD:
        k = KEY[p]
        rows["native", p] = load(T / f"native_{p[1]}.jsonl")
        for a in REFS:
            rows[a, p] = load(T / f"{a}_{k}.jsonl")
        rows["recover", p] = load(GEN / "recover" / "test" / f"recover_{k}.jsonl")
        rows[ARM, p] = load(OUT / "test" / f"{ARM}_{k}.jsonl")
    chosen = json.loads((OUT / "chosen.json").read_text())
    assert all((r["method"], r["deactivate"], r["ratio"]) == (chosen["method"], chosen["deactivate"], chosen["ratio"])
               for p in HELD for r in rows[ARM, p]), "test runs not at the chosen setting"
    ids = [r["id"] for r in rows["instruction", HELD[0]]]
    assert all([r["id"] for r in rs] == ids for rs in rows.values())
    ALL = ("native",) + refs + (ARM,)
    ok = {key: np.array([success(r) for r in rs], dtype=float) for key, rs in rows.items()}
    cor = {key: np.array([correct(r) for r in rs]) for key, rs in rows.items()}
    sc = {key: score(rs) for key, rs in rows.items()}
    n = len(ids)
    boot = np.random.default_rng(SEED).integers(0, n, (N_BOOT, n))
    item_mean = lambda a: np.mean([ok[a, p] for p in HELD], axis=0)
    out = {"held_out_pairs": [KEY[p] for p in HELD], "chosen": chosen,
           "dev_grid": json.loads((OUT / "dev_grid.json").read_text()), "n_boot": N_BOOT, "seed": SEED,
           "means": {a: {c: float(np.mean([sc[a, p][c] for p in HELD])) for c in
                         ("success", "accuracy", "in_lang", "english", "capped")} | {"success_ci": ci(item_mean(a), boot)}
                     for a in ALL},
           "comparisons": {}}
    for a, b in ((ARM, "instruction"), (ARM, "instruction_steer_prompt"), (ARM, "instruction_steer"), (ARM, "recover"),
                 (ARM, "native")):
        per = {}
        for p in HELD:
            g, l, pv = mcnemar([bool(x) for x in ok[b, p]], [bool(x) for x in ok[a, p]])
            per[KEY[p]] = dict(gained=int(g), lost=int(l), p=pv)
        for d, q in zip(per.values(), holm([d["p"] for d in per.values()])):
            d["p_holm"] = q
        cnt = lambda k, s: sum(d[k] < 0.05 and (d["gained"] - d["lost"]) * s > 0 for d in per.values())
        out["comparisons"][f"{a}-{b}"] = dict(
            diff_ci=ci(item_mean(a) - item_mean(b), boot),
            better_worse={k: [cnt(k, 1), cnt(k, -1)] for k in ("p", "p_holm")}, per_pair=per)
    idx = np.concatenate([np.arange(n)[None], boot])
    kap = {a: np.stack([kappa(cor[a, p][idx], cor["native", p][idx]) for p in HELD], 1) for a in refs + (ARM,)}
    summ = lambda x: dict(mean=float(x[0].mean()), ci=[float(v) for v in np.percentile(x[1:].mean(1), [2.5, 97.5])])
    out["kappa_native"] = {a: summ(kap[a]) for a in kap}

    print(f"\n{MODEL}: {len(HELD)} held-out pairs, test (n = {n} per pair); chosen on dev: {chosen['config']}")
    print(f"{'':26}{'success [95% CI]':>24}{'accuracy':>10}{'in T':>8}{'capped':>8}{'kappa native':>14}")
    for a in ALL:
        m = out["means"][a]
        kn = f"{out['kappa_native'][a]['mean']:.3f}" if a in out["kappa_native"] else ""
        print(f"{a:26}{fmt(m['success_ci']):>24}{m['accuracy']:>10.3f}{m['in_lang']:>8.3f}{m['capped']:>8.3f}{kn:>14}")
    print("\narm - reference: mean success difference [95% CI]; pairs better/worse, p < 0.05 (Holm)")
    for name, d in out["comparisons"].items():
        bw = d["better_worse"]
        print(f"{name:42}{fmt(d['diff_ci'], '+'):>26}   {bw['p'][0]}/{bw['p'][1]} ({bw['p_holm'][0]}/{bw['p_holm'][1]})")
    tmp = RES / f".{ARM}.json.tmp"
    tmp.write_text(json.dumps(out, indent=1) + "\n")
    tmp.rename(RES / f"{ARM}.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("work", "analyse"))
    ap.add_argument("--main", action="store_true", help="work: wait for the model's analysis before exiting 0")
    a = ap.parse_args()
    if a.stage == "analyse":
        analyse()
    else:
        sys.exit(work(a.main))


if __name__ == "__main__":
    main()
