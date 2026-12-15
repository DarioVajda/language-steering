"""Instruction vs language steering on cross-lingual MGSM: the main experiment (langsteer.mgsm), with POLS.

The arms (prompts in langsteer.mgsm):
  source, native            the question in S (the reference; target language S), resp. in T (the ceiling)
  instruction               the S question + "Answer in <T>." written in S; with INSTRUCTION_ARMS, its variants:
  instruction_en, instruction_system, instruction_target   the instruction in English, as a system message, in T
  steer                     the S question, + alpha * v_(S->T)(l) at every position from the user message on
  instruction_steer         the instruction prompt, + alpha * v_(S->T)(l)
  steer_prompt, instruction_steer_prompt   the same, but steering the prompt only: instruction_steer_prompt is POLS
  instruction_en_steer_prompt              the instruction_en prompt, steering the prompt only
  instruction_steer_prompt_random          controls for instruction_steer_prompt, at its chosen setting: per item,
  instruction_steer_prompt_wrong           a random direction of the norm of alpha * v_(S->T)(l), resp.
                                           alpha * v_(S->U)(l) for a language U != S, T drawn uniformly
                                           (seeded by arm, S, T and item id)
v_(S->T)(l) = mu_T(l) - mu_S(l) (pols.vectors). Decoding: greedy, at most 2048 new tokens (langsteer.model); split:
50 dev / 200 test items; the layer grid is the model's (langsteer.models.MODELS), the alpha grid ALPHAS. The prompt
variants instruction_first and those with a prefill are langsteer.mgsm.prompt_variants.

Stages (`work`; each task is skipped if its output exists):
  vectors   mu_L of the 11 languages at the grid layers -> results/<model>/generations/vectors.pt
  dev       source, native, the four instruction variants (INSTRUCTION_ARMS), and each steering arm over layer x
            alpha, on the dev items of the 11 tuning pairs; one task per configuration -> generations/dev/<unit>.jsonl
  select    per steering arm, the (layer, alpha) with the highest success rate averaged over the 11 tuning pairs;
            ties go to the smaller alpha, then the earlier layer -> generations/chosen.json. The instruction variant
            the same way, ties to the first (the instruction) -> generations/chosen_instruction.json
  test      source, native, instruction, the steering arms at their chosen settings and the two controls at that of
            instruction_steer_prompt, and the instruction variant chosen on dev if it is not the instruction, on the
            test items of all 110 pairs; one task per arm and pair, or for source and native (which depend only on
            S, resp. T) per language -> generations/test/<unit>.jsonl
  summary   scored with langsteer.judge (success = correct AND in the wanted language: T, or S for the source
            reference); exact McNemar test on per-item success within each pair, against the instruction (and for
            the controls against instruction_steer_prompt, vs_steer); means over the tuning pairs, the 99 held-out
            pairs and all 110, and per source and per target language over the held-out pairs. Held-out pairs
            better / worse (better_worse): p < 0.05, uncorrected (p) and Holm-corrected over the 99 held-out pairs of
            each comparison (p_holm) -> results/<model>/summary.json
A unit's prompts are batched the same way every time (sorted by length, at most 128 per batch), so its output does
not depend on which worker ran it.

Usage: python -m langsteer.run --models <model> --gpus <n> mgsm.steering work   # every stage
       python -m langsteer.run --models <model> mgsm.steering select | summary  # again, from the generations
"""
import argparse
import functools
import json
import random
import sys

import torch

from langsteer import pipeline
from langsteer.judge import load, score, success
from langsteer.languages import LANGS, flores
from langsteer.mgsm import (HELD, KEY, PAIRS, PREFILL_ARMS, TUNE, MGSM, accuracy, forced, prompt, results, split,
                            system)
from langsteer.models import MODELS, selected
from langsteer.stats import holm, mcnemar

MODEL = selected()
LAYERS = MODELS[MODEL]["layers"]
RES = results(MODEL)
GEN = RES / "generations"
ALPHAS = (0.25, 0.5, 1, 2, 3)
STEER_ARMS = ("steer", "instruction_steer", "steer_prompt", "instruction_steer_prompt", "instruction_en_steer_prompt")
CONTROL_ARMS = ("instruction_steer_prompt_random", "instruction_steer_prompt_wrong")
INSTRUCTION_ARMS = ("instruction", "instruction_en", "instruction_system", "instruction_target")  # the first: default
STEERED_PROMPT_ARMS = ("instruction_steer_prompt_prefill",)  # at the setting of instruction_steer_prompt, prompt only
BASE_ARMS = ("source", "native", "instruction") + STEER_ARMS + CONTROL_ARMS
COLS = ("success", "accuracy", "in_lang", "english", "capped")


@functools.cache
def model():
    from langsteer.model import Model
    return Model(MODEL)


@functools.cache
def means():
    return torch.load(GEN / "vectors.pt")


def chosen():
    return json.loads((GEN / "chosen.json").read_text())


def units(stage):
    """{unit name: (arm, layer, alpha, [(row, src, tgt)])} of a stage (src is None for native, tgt for source)."""
    sp = split()
    if stage == "dev":
        items = lambda: [(r, s, t) for s, t in TUNE for r in sp["dev"]]
        u = {arm: (arm, None, None, items()) for arm in ("source", "native") + INSTRUCTION_ARMS}
        for arm in STEER_ARMS:
            for l in LAYERS:
                for a in ALPHAS:
                    u[f"{arm}_L{l}_a{a}"] = (arm, l, a, items())
        return u
    ch = chosen()
    u = {}
    for L in LANGS:
        u[f"source_{L}"] = ("source", None, None, [(r, L, None) for r in sp["test"]])
        u[f"native_{L}"] = ("native", None, None, [(r, None, L) for r in sp["test"]])
    for p in PAIRS:
        for arm in ("instruction",) + STEER_ARMS:
            l, a = (ch[arm]["layer"], ch[arm]["alpha"]) if arm in STEER_ARMS else (None, None)
            u[f"{arm}_{KEY[p]}"] = (arm, l, a, [(r, *p) for r in sp["test"]])
        for arm in CONTROL_ARMS:
            l, a = ch["instruction_steer_prompt"]["layer"], ch["instruction_steer_prompt"]["alpha"]
            u[f"{arm}_{KEY[p]}"] = (arm, l, a, [(r, *p) for r in sp["test"]])
    variant = json.loads((GEN / "chosen_instruction.json").read_text())["arm"]
    if variant != "instruction":
        for p in PAIRS:
            u[f"{variant}_{KEY[p]}"] = (variant, None, None, [(r, *p) for r in sp["test"]])
    return u


def vector(arm, mu, layer, alpha, row, src, tgt):
    """The vector added for one item, and the wrong target U (for the wrong-target control, else None)."""
    v = alpha * (mu[tgt][layer] - mu[src][layer])
    if arm not in CONTROL_ARMS:
        return v, None
    rng = random.Random(f"{arm}|{src}|{tgt}|{row['id']}")
    if arm.endswith("_wrong"):
        u = rng.choice([L for L in LANGS if L not in (src, tgt)])
        return alpha * (mu[u][layer] - mu[src][layer]), u
    d = torch.randn(v.shape, generator=torch.Generator().manual_seed(rng.getrandbits(63)))
    return (d * v.float().norm() / d.norm()).to(v.dtype), None


def prompt_only(arm):
    return arm.endswith("_prompt") or arm in CONTROL_ARMS or arm in STEERED_PROMPT_ARMS


def run_unit(M, mu, arm, layer, alpha, items):
    from pols.hooks import Steer
    texts = [prompt(arm, r, s, t) for r, s, t in items]
    po = prompt_only(arm)
    vs = [vector(arm, mu, layer, alpha, r, s, t) for r, s, t in items] if layer else [(None, None)] * len(items)
    steer = Steer(layer, [x for x, _ in vs], prompt_only=po) if layer else None
    fs = [forced(arm, t) for _, _, t in items]
    prefix = [M.tok(f, add_special_tokens=False).input_ids for f in fs] if arm in PREFILL_ARMS else None
    res = M.generate(texts, steer, [system(arm, s, t) for _, s, t in items], prefix=prefix)
    task = MGSM()
    # with a forced start: response = the forced start + the continuation, n_tokens counts the continuation
    # lang: the language the answer is wanted in (S for the source reference, else T)
    return [dict(id=r["id"], src=s, tgt=t, lang=s if arm == "source" else t, arm=arm, layer=layer, alpha=alpha,
                 prompt_only=po, answer=r["answer"], pred=task.parse(out), system=system(arm, s, t), wrong_target=u,
                 input=x, response=out, n_tokens=k, capped=c) | ({"forced": f} if f else {})
            for (r, s, t), x, (_, u), (out, k, c, *_), f in zip(items, texts, vs, res, fs)]


def unit_task(stage, name, unit, folder=None):
    """The task of generating one unit into generations/<folder or stage>/<name>.jsonl."""
    out = GEN / (folder or stage) / f"{name}.jsonl"

    def run():
        rows = run_unit(model(), means(), *unit)
        pipeline.write_jsonl(out, rows)
        print(f"{stage} {name}: acc {accuracy(rows):.2f} capped {sum(r['capped'] for r in rows)}"
              f" | {rows[0]['response'][:60]!r}", flush=True)
    return pipeline.Task(f"{stage}/{name}", out, run)


def vectors():
    mu = {L: model().mean_states(flores(L)) for L in LANGS}
    pipeline.save_torch(GEN / "vectors.pt", {L: {l: mu[L][l].cpu() for l in LAYERS} for L in LANGS})


def stages():
    task = lambda stage: lambda: [unit_task(stage, n, u) for n, u in units(stage).items()]
    return [pipeline.Stage("vectors", lambda: [pipeline.Task("vectors", GEN / "vectors.pt", vectors)]),
            pipeline.Stage("dev", task("dev"), until=GEN / "chosen_instruction.json"),
            pipeline.Stage("select", lambda: [pipeline.Task("select", GEN / "chosen_instruction.json", select,
                                                            gpu=False)], gpu=False),
            pipeline.Stage("test", task("test")),
            pipeline.Stage("summary", lambda: [pipeline.Task("summary", RES / "summary.json", summary, gpu=False)],
                           gpu=False)]


# ---------------------------------------------------------------- selection and summary
def correct(ds):
    """Add p_holm to the comparisons ds (one per held-out pair): Holm over the pairs."""
    for d, q in zip(ds, holm([d["p"] for d in ds])):
        d["p_holm"] = q


def better_worse(ds):
    """Number of comparisons significantly better / worse, uncorrected (p) and Holm-corrected (p_holm)."""
    return {k: [sum(d[k] < 0.05 and d["gained"] > d["lost"] for d in ds),
                sum(d[k] < 0.05 and d["gained"] < d["lost"] for d in ds)]
            for k in ("p", "p_holm")}


def by_pair(rows):
    g = {}
    for r in rows:
        g.setdefault(KEY[(r["src"], r["tgt"])], []).append(r)
    return g


def complete(stage):
    missing = [n for n in units(stage) if not (GEN / stage / f"{n}.jsonl").exists()]
    if missing:
        sys.exit(f"{len(missing)} {stage} units are missing (e.g. {missing[0]}): run mgsm.steering work")


def select():
    """{steering arm: {layer, alpha, mean_success}} chosen on dev, the dev grids, the dev baselines and the chosen
    instruction variant; prints the dev scores."""
    complete("dev")
    dev = {f.stem: by_pair(load(f)) for f in sorted((GEN / "dev").glob("*.jsonl"))}
    keys = [KEY[p] for p in TUNE]
    print("dev, success / accuracy / in the wanted language per tuning pair")
    print(f"{'':18}" + "".join(f"{k:>16}" for k in keys))
    base = {}
    for arm in ("source", "native") + INSTRUCTION_ARMS:
        s = {k: score(dev[arm][k]) for k in keys}
        base[arm] = sum(s[k]["success"] for k in keys) / len(keys)
        print(f"{arm[:18]:18}" + "".join(f"  {s[k]['success']:.2f} {s[k]['accuracy']:.2f} {s[k]['in_lang']:.2f}"
                                         for k in keys) + f"   mean success {base[arm]:.3f}")
    ch, grid = {}, {}
    for arm in STEER_ARMS:
        means = {}
        for name, g in dev.items():
            r0 = next(iter(g.values()))[0]
            if r0["arm"] == arm:
                means[(r0["layer"], r0["alpha"])] = sum(score(g[k])["success"] for k in keys) / len(keys)
        # rounded, so that equal success counts tie exactly whatever the order of the float sum
        (layer, alpha) = min(means, key=lambda k: (-round(means[k], 9), k[1], k[0]))
        ch[arm] = dict(layer=layer, alpha=alpha, mean_success=means[(layer, alpha)])
        grid[arm] = [dict(layer=l, alpha=a, mean_success=m) for (l, a), m in sorted(means.items())]
        print(f"\n{arm}: mean dev success over tuning pairs (rows: layer, columns: alpha)")
        alphas = sorted({a for _, a in means})
        print(f"{'':6}" + "".join(f"{a:>7}" for a in alphas))
        for l in sorted({l for l, _ in means}):
            print(f"{l:>6}" + "".join(f"{means[(l, a)]:>7.3f}" for a in alphas))
        print(f"chosen: layer {layer}, alpha {alpha} ({means[(layer, alpha)]:.3f})")
    (GEN / "chosen.json").write_text(json.dumps(ch, indent=1) + "\n")
    variant = min(INSTRUCTION_ARMS, key=lambda a: (-base[a], INSTRUCTION_ARMS.index(a)))
    print(f"\ninstruction variant: {variant} ({base[variant]:.3f})")
    pipeline.write_json(GEN / "chosen_instruction.json",
                        dict(arm=variant, mean_success={a: base[a] for a in INSTRUCTION_ARMS}))
    return ch, grid, base, variant


def mean(test, pairs, arm, c):
    return sum(test[KEY[p]][arm][c] for p in pairs) / len(pairs)


def summary():
    out = {"tuning_pairs": [KEY[p] for p in TUNE]}
    out["chosen"], out["dev_grid"], out["dev_baselines"], variant = select()
    out["instruction_variant"] = variant
    extra = (variant,) if variant != "instruction" else ()
    ARMS = BASE_ARMS + extra
    complete("test")
    T = GEN / "test"
    src = {L: load(T / f"source_{L}.jsonl") for L in LANGS}
    nat = {L: load(T / f"native_{L}.jsonl") for L in LANGS}
    test = out["test"] = {}
    print("\ntest success per pair (n = 200; * McNemar p < 0.05 against the instruction; T: tuning pair)")
    print(f"{'':8}" + "".join(f"{a[:14]:>16}" for a in ARMS))
    for p in PAIRS:
        k = KEY[p]
        rows = {"source": src[p[0]], "native": nat[p[1]]}
        rows.update({arm: load(T / f"{arm}_{k}.jsonl") for arm in ("instruction",) + STEER_ARMS + CONTROL_ARMS + extra})
        base = rows["instruction"]
        res = test[k] = {}
        cells = []
        for arm in ARMS:
            d = res[arm] = score(rows[arm])
            mark = " "
            if arm not in ("instruction", "source"):
                assert [r["id"] for r in rows[arm]] == [r["id"] for r in base]
                n01, n10, pv = mcnemar([success(r) for r in base], [success(r) for r in rows[arm]])
                d.update(gained=n01, lost=n10, p=pv)
            if arm in CONTROL_ARMS:
                isp = [success(r) for r in rows["instruction_steer_prompt"]]
                n01, n10, pv = mcnemar(isp, [success(r) for r in rows[arm]])
                d["vs_steer"] = dict(gained=n01, lost=n10, p=pv)
                mark = "*" if pv < 0.05 else " "
            if arm in STEER_ARMS:
                d.update(layer=out["chosen"][arm]["layer"], alpha=out["chosen"][arm]["alpha"])
            cells.append(f"{d['success']:>15.2f}{mark}")
        print(f"{k:6}{'T' if p in TUNE else ' ':2}" + "".join(cells))

    tested = [arm for arm in ARMS if arm not in ("instruction", "source")]
    for arm in tested:
        correct([test[KEY[p]][arm] for p in HELD])
    for arm in CONTROL_ARMS:
        correct([test[KEY[p]][arm]["vs_steer"] for p in HELD])
    out["better_worse"] = {arm: better_worse([test[KEY[p]][arm] for p in HELD]) for arm in tested}
    out["better_worse_vs_steer"] = {arm: better_worse([test[KEY[p]][arm]["vs_steer"] for p in HELD])
                                    for arm in CONTROL_ARMS}

    groups = {"tuning": TUNE, "held_out": HELD, "all": PAIRS}
    out["means"] = {g: {arm: {c: mean(test, ps, arm, c) for c in COLS} for arm in ARMS} for g, ps in groups.items()}
    for g, ps in groups.items():
        print(f"\n== mean over the {len(ps)} {g} pairs")
        print(f"{'':26}" + "".join(f"{c:>9}" for c in COLS) + "   held-out pairs better / worse than instruction (Holm)")
        for arm in ARMS:
            sig = ""
            if g == "held_out" and arm in tested:
                bw = out["better_worse"][arm]
                sig = f"   {bw['p'][0]} / {bw['p'][1]}   ({bw['p_holm'][0]} / {bw['p_holm'][1]})"
            print(f"{arm:26}" + "".join(f"{out['means'][g][arm][c]:>9.3f}" for c in COLS) + sig)

    print("\ncontrols against instruction + prompt-only steering, held-out pairs better / worse (Holm)")
    for arm, bw in out["better_worse_vs_steer"].items():
        print(f"{arm:26}   {bw['p'][0]} / {bw['p'][1]}   ({bw['p_holm'][0]} / {bw['p_holm'][1]})")

    for side, i in (("source", 0), ("target", 1)):
        out[f"by_{side}"] = {L: {arm: sum(test[KEY[p]][arm]["success"] for p in HELD if p[i] == L) / 9
                                 for arm in ARMS} for L in LANGS}
        print(f"\n== mean held-out success by {side} language (9 pairs each)")
        print(f"{'':6}" + "".join(f"{a[:14]:>16}" for a in ARMS))
        for L in LANGS:
            print(f"{L:6}" + "".join(f"{out[f'by_{side}'][L][arm]:>16.3f}" for arm in ARMS))
    pipeline.write_json(RES / "summary.json", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("work", "select", "summary"))
    a = ap.parse_args()
    if a.stage == "work":
        sys.exit(pipeline.work(stages(), GEN / "claims" / "steering", prepare=model))
    select() if a.stage == "select" else summary()


if __name__ == "__main__":
    main()
