"""The prefill added to the baselines on cross-lingual MGSM: ReCoVeR and LAPE (langsteer.mgsm.baselines) with the
answer started by "Let's think step by step." in T, as instruction_prefill and instruction_steer_prompt_prefill do for
the instruction and POLS (langsteer.mgsm.prompt_variants), so that every method is compared with and without the
prefill.

  recover_prefill  recover at its alpha chosen on dev (generations/recover/chosen.json), with the forced start
  lape_prefill     lape at its configuration chosen on dev (generations/lape/chosen.json), with the forced start

Neither is tuned again: like instruction_steer_prompt_prefill, each reuses the setting of its arm without the prefill.
Both methods steer every position as published (the prompt, and every answer token), so the forced start, a part of
the answer, is steered too (our prompt-only steering leaves it alone because it steers the prompt only). The language
is judged on the continuation only (the forced start removed), the correctness on the whole answer, as in
prompt_variants. Run on the test items of the 99 held-out pairs, like recover and lape; prompts, decoding (greedy,
at most 2048 new tokens) and batching are those of mgsm.steering.

Stages (`work`, after mgsm.baselines for both methods; claims under generations/claims/baselines_prefill/):
  test      one task per arm and held-out pair -> generations/<arm>/test/<arm>_<S>-<T>.jsonl
  analyse   the mean success, accuracy and in-T rate over the held-out pairs and the success per pair of these arms
            and those they are compared with -> results/<model>/baselines_prefill.json
The paired tests against the other arms are mgsm.main_tests's.

Usage: python -m langsteer.run --models <model> --gpus <n> mgsm.baselines_prefill work
       python -m langsteer.run --models <model> mgsm.baselines_prefill analyse
"""
import argparse
import json
import sys

from langsteer import pipeline
from langsteer.languages import COT
from langsteer.mgsm import HELD, KEY, MGSM, accuracy, continuation, prompt, split
from langsteer.mgsm.steering import GEN, MODEL, RES, model

ARMS = ("recover_prefill", "lape_prefill")
OUT = RES / "baselines_prefill.json"
# the arms reported with them: the test runs of langsteer.mgsm.steering and langsteer.mgsm.baselines
SHOWN = ("instruction", "instruction_prefill", "recover", "recover_prefill", "lape", "lape_prefill",
         "instruction_steer_prompt", "instruction_steer_prompt_prefill", "native")


def chosen(arm):
    return json.loads((GEN / arm.removesuffix("_prefill") / "chosen.json").read_text())


def path(arm, p):
    """The test file of an arm on a pair (of any arm SHOWN)."""
    k = KEY[p]
    if arm == "native":
        return GEN / "test" / f"native_{p[1]}.jsonl"
    if arm in ("recover", "lape") + ARMS:
        return GEN / arm / "test" / f"{arm}_{k}.jsonl"
    return GEN / "test" / f"{arm}_{k}.jsonl"


def units():
    """[(task, arm, pair)] in order: both arms of a pair together."""
    return [(f"test/{arm}_{KEY[p]}", arm, p) for p in HELD for arm in ARMS]


def run_unit(M, arm, p):
    src, tgt = p
    test = split()["test"]
    texts = [prompt("instruction", r, src, tgt) for r in test]
    prefix = [M.tok(COT[tgt], add_special_tokens=False).input_ids] * len(test)
    ch = chosen(arm)
    if arm == "recover_prefill":
        import torch

        from recover.hooks import Recover
        from recover.vectors import vector
        mu = torch.load(GEN / "recover" / "vectors.pt")
        steer = Recover([vector(mu, src, tgt)] * len(test), ch["alpha"], restore_norm=True)
        extra = dict(layer="all", alpha=ch["alpha"], restore_norm=True)
    else:
        from lape.hooks import Lape, Neurons
        steer = Neurons(Lape.chosen(MODEL, ch), [(src, tgt)] * len(test))
        extra = dict(layer="all", method=ch["method"], deactivate=ch["deactivate"], ratio=ch["ratio"])
    res = M.generate(texts, steer, prefix=prefix)
    task = MGSM()
    # response = the forced start + the continuation (scored on the whole), n_tokens counts the continuation
    return [dict(id=r["id"], src=src, tgt=tgt, lang=tgt, arm=arm, **extra, prompt_only=False, answer=r["answer"],
                 pred=task.parse(out), system=None, input=x, response=out, n_tokens=k, capped=c, forced=COT[tgt])
            for r, x, (out, k, c, _) in zip(test, texts, res)]


def task(name, arm, p):
    def run():
        rows = run_unit(model(), arm, p)
        pipeline.write_jsonl(path(arm, p), rows)
        print(f"{MODEL} {name}: acc {accuracy(rows):.2f} capped {sum(r['capped'] for r in rows)} | "
              f"{rows[0]['response'][:60]!r}", flush=True)
    return pipeline.Task(name, path(arm, p), run)


def stages():
    return [pipeline.Stage("test", lambda: [task(*u) for u in units()]),
            pipeline.Stage("analyse", lambda: [pipeline.Task("analyse", OUT, analyse, gpu=False)], gpu=False)]


def analyse():
    from langsteer.judge import load, score

    for arm in ARMS:
        ch = chosen(arm)
        for p in HELD:
            rs = load(path(arm, p))
            assert all(r["forced"] == COT[p[1]] for r in rs)
            if arm == "recover_prefill":
                assert all(r["alpha"] == ch["alpha"] for r in rs), "not at the chosen setting"
            else:
                assert all((r["method"], r["deactivate"], r["ratio"]) == (ch["method"], ch["deactivate"], ch["ratio"])
                           for r in rs), "not at the chosen setting"
    # the language judged on what the model generated (without a forced start), the answer on all of it
    sc = {(a, p): score([dict(r, response=continuation(r)) for r in load(path(a, p))]) for a in SHOWN for p in HELD}
    cols = ("success", "accuracy", "in_lang", "english", "capped")
    out = {"held_out_pairs": [KEY[p] for p in HELD], "settings": {a: chosen(a) for a in ARMS},
           "means": {a: {c: sum(sc[a, p][c] for p in HELD) / len(HELD) for c in cols} for a in SHOWN},
           "per_pair": {a: {KEY[p]: {c: sc[a, p][c] for c in cols} for p in HELD} for a in SHOWN}}
    print(f"\n{MODEL}: {len(HELD)} held-out pairs, test; mean over the pairs")
    print(f"{'':34}" + "".join(f"{c:>10}" for c in cols))
    for a in SHOWN:
        print(f"{a:34}" + "".join(f"{out['means'][a][c]:>10.3f}" for c in cols))
    pipeline.write_json(OUT, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("work", "analyse"))
    a = ap.parse_args()
    if a.stage == "analyse":
        analyse()
    else:
        sys.exit(pipeline.work(stages(), GEN / "claims" / "baselines_prefill", prepare=model))


if __name__ == "__main__":
    main()
