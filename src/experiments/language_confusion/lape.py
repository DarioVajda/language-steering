"""LAPE language-specific neurons (Tang et al., ACL 2024; CLaS-Bench's intervention) as a baseline on the cross-lingual
LCB, as ReCoVeR in recover.py: the neurons of ../lape/neurons.py, the intervention of Model.generate(lape=...) in
../mgsm_steering/generate.py (checked against CLaS-Bench's code by ../lape/check.py), with S = en (the language of the
LCB prompts) and T the target language: with deactivation, en's neurons are set to 0, then T's get their mean
activation, added or in place of theirs, in every MLP at every position (prompt and generated tokens).

The protocol is the one of our steering on LCB and of recover.py: the LCB prompt as is is the only user message, greedy,
at most 100 new tokens; the dev split (102 prompts) for selection, the test split (197) once. The setting is one of
CLaS-Bench's 12 configurations (neurons.CONFIGS: method x {activate T only, deactivate en + activate T} x neuron ratio
{1, 3, 5}%), chosen on dev by the rule of recover.py and analyse.select: the highest LPR among the configurations whose
degenerate rate is at most the instruction's + 0.05 (the instruction's dev rows of recover.py); ties to the lower
degenerate rate, then the earlier configuration of CONFIGS. Per language, and shared (mean over the languages, within
the degenerate limit in every language). It is compared on test with the instruction, our two instruction + steering
arms and ReCoVeR (their test runs).

Outputs in results/<LCB_MODEL>/generations/lape/: <T>_dev.jsonl, <T>_test.jsonl (per-language configuration),
<T>_test_universal.jsonl (shared); the analysis in results/<LCB_MODEL>/summary_lape.json. A stage whose output exists
is skipped, so a run resumes. A run holds a claim on the model (generations/lape/claim; as ../lape/neurons.py), so
that the workers of ../lape/run.sh can start it from any job.

Usage: LCB_MODEL=<model> python src/experiments/language_confusion/lape.py            # every stage, then the analysis
       LCB_MODEL=<model> python src/experiments/language_confusion/lape.py --analyse
The first exits 0 if the analysis already exists, 2 once it has made it, 3 if another worker holds the model or the
neurons are not identified yet.
"""
import argparse
import json
import sys
from pathlib import Path

import analyse
import data
import generate as lcb  # LANGS, write
from recover import INSTR, compare, load, mgsm_generator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lape"))
import neurons  # noqa: E402

ARM = "lape"
OUT = analyse.GEN / ARM
CONFIGS = {neurons.config_name(c): c for c in neurons.CONFIGS}
NAMES = list(CONFIGS)
REC = analyse.GEN / "recover"


def run(M, items, name):
    L = items[0]["lang"]
    m, d, r = CONFIGS[name]
    res = M.generate([x["prompt"] for x in items], vecs=[("en", L)] * len(items),
                     lape=neurons.Lape.load(analyse.MODEL, m, d, r))
    rows = [dict(x, cond=ARM, config=name, method=m, deactivate=d, ratio=r, response=t, n_tokens=k, capped=c)
            for x, (t, k, c) in zip(items, res)]
    print(f"{L} {items[0]['split']} {name} | LPR {analyse.score(rows)['lpr']:.2f} | {res[0][0][:70]!r}", flush=True)
    return rows


def dev_scores(L):
    """{config or INSTR: dev scores} of language L."""
    out = {INSTR: analyse.score([r for r in load(REC / f"{L}_dev.jsonl") if tuple(
        (r["cond"], r["alpha"], r["restore_norm"], r["layer"])) == INSTR])}
    g = {}
    for r in load(OUT / f"{L}_dev.jsonl"):
        g.setdefault(r["config"], []).append(r)
    return out | {k: analyse.score(v) for k, v in g.items()}


def select(scores_by_lang):
    """The configuration shared by the languages {lang: dev scores} (one language: per-language), with the rule of
    recover.select."""
    S = list(scores_by_lang.values())
    mean = lambda k, m: sum(s[k][m] for s in S) / len(S)
    within = lambda k: all(s[k]["degenerate"] <= s[INSTR]["degenerate"] + analyse.MAX_EXTRA_DEGENERATE for s in S)
    ok = [k for k in NAMES if within(k)] or [min(NAMES, key=lambda k: mean(k, "degenerate"))]
    return min(ok, key=lambda k: (-round(mean(k, "lpr"), 9), round(mean(k, "degenerate"), 9), NAMES.index(k)))


def stages():
    OUT.mkdir(parents=True, exist_ok=True)
    M = None
    for L in lcb.LANGS:
        f = OUT / f"{L}_dev.jsonl"
        rows = load(f) if f.exists() else []
        have = {r["config"] for r in rows}
        if set(NAMES) - have:
            M = M or mgsm_generator().Model(analyse.MODELS[analyse.MODEL]["hf"])
            items = [dict(r, split="dev") for r in data.load("dev", [L])]
            for n in NAMES:
                if n not in have:
                    rows += run(M, items, n)
            lcb.write(rows, f)
    dev = {L: dev_scores(L) for L in lcb.LANGS}
    shared = select(dev)
    print(f"shared configuration {shared}", flush=True)
    for setting in ("test", "test_universal"):
        for L in lcb.LANGS:
            f = OUT / f"{L}_{setting}.jsonl"
            if not f.exists():
                M = M or mgsm_generator().Model(analyse.MODELS[analyse.MODEL]["hf"])
                n = select({L: dev[L]}) if setting == "test" else shared
                lcb.write(run(M, [dict(r, split="test") for r in data.load("test", [L])], n), f)


PAIRS = ((ARM, "instruction"), (ARM, "instruction_steer"), (ARM, "instruction_steer_prompt"), (ARM, "recover"))
SHOWN = ("instruction", ARM, "recover", "instruction_steer", "instruction_steer_prompt")


def test_rows(L, setting, name):
    """{cond: rows}: LAPE (at name), the instruction and our two arms (our original test runs), ReCoVeR (its test run
    of the same setting)."""
    lape = load(OUT / f"{L}_{setting}.jsonl")
    assert all((r["cond"], r["config"]) == (ARM, name) for r in lape), (L, setting)
    orig = load(analyse.GEN / f"{L}_{setting}.jsonl")
    prompt = load(analyse.GEN / f"{L}_{setting}_prompt.jsonl")
    return {ARM: lape, "instruction": [r for r in orig if r["cond"] == "instruction"],
            "instruction_steer": [r for r in orig if r["cond"] == "instruction_steer"],
            "instruction_steer_prompt": [r for r in prompt if r["cond"] == "instruction_steer"],
            "recover": load(REC / f"{L}_{setting}.jsonl")}


def run_analysis():
    dev = {L: dev_scores(L) for L in lcb.LANGS}
    shared = select(dev)
    out = {"arm": ARM, "configs": NAMES, "shared": shared}
    for setting in ("test", "test_universal"):
        res = out[setting] = {}
        for L in lcb.LANGS:
            n = select({L: dev[L]}) if setting == "test" else shared
            by = test_rows(L, setting, n)
            d = res[L] = {"scores": {c: analyse.score(v) for c, v in by.items()}, "config": n,
                          "compare": {f"{x}-{y}": compare(by[y], by[x]) for x, y in PAIRS}}
            if setting == "test":
                d["dev_grid"] = [dict(config=k, **{m: dev[L][k][m] for m in ("lpr", "english", "degenerate",
                                                                             "thinking")}) for k in NAMES]
                d["dev_instruction"] = {m: dev[L][INSTR][m] for m in ("lpr", "english", "degenerate", "thinking")}
        for pair in (f"{x}-{y}" for x, y in PAIRS):
            cs = [res[L]["compare"][pair] for L in lcb.LANGS]
            for c, q in zip(cs, analyse.holm([c["p"] for c in cs])):
                c["p_holm"] = q
        res["mean_lpr"] = {c: sum(res[L]["scores"][c]["lpr"] for L in lcb.LANGS) / len(lcb.LANGS) for c in SHOWN}
    (analyse.RESULTS / f"summary_{ARM}.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"\n{analyse.MODEL}: {ARM} on LCB (test, 197 prompts per language); shared configuration {shared}")
    for setting in ("test", "test_universal"):
        res = out[setting]
        print(f"\n== {'per-language configuration' if setting == 'test' else 'shared configuration'}: LPR (degenerate)")
        print(f"{'':26}" + "".join(f"{L:>12}" for L in lcb.LANGS) + f"{'mean':>8}")
        for c in SHOWN:
            print(f"{c:26}" + "".join(f"{res[L]['scores'][c]['lpr']:>6.2f} ({res[L]['scores'][c]['degenerate']:.2f})"
                                      for L in lcb.LANGS) + f"{res['mean_lpr'][c]:>8.3f}")
        print(f"{'  configuration':26}" + "".join(f"{res[L]['config']:>24}" for L in lcb.LANGS))
        for pair in (f"{x}-{y}" for x, y in PAIRS):
            cs = {L: res[L]["compare"][pair] for L in lcb.LANGS}
            sig = lambda k: (sum(c[k] < .05 and c["better"] > c["worse"] for c in cs.values()),
                             sum(c[k] < .05 and c["better"] < c["worse"] for c in cs.values()))
            print(f"  {pair:44}" + " ".join(f"{L} {c['diff']:+.2f} {c['better']}/{c['worse']}" for L, c in cs.items())
                  + f"   p: {sig('p')}, Holm: {sig('p_holm')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyse", action="store_true")
    a = ap.parse_args()
    if a.analyse:
        return run_analysis()
    if (analyse.RESULTS / f"summary_{ARM}.json").exists():
        sys.exit(0)
    if not all(neurons.masks_path(analyse.MODEL, r).exists() for r in neurons.TOP_RATES):
        sys.exit(3)
    c = neurons.Claim(OUT / "claim")
    if not c.take():
        sys.exit(3)
    try:
        stages()
        run_analysis()
    finally:
        c.release()
    sys.exit(2)


if __name__ == "__main__":
    main()
