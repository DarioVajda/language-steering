"""The prefill added to the baselines on cross-lingual MGSM: ReCoVeR (recover.py) and LAPE (lape.py) with the answer
started by "Let's think step by step." in T, as instruction_prefill and instruction_steer_prompt_prefill do for the
instruction and our steering (generate_pairs.py), so that every method is compared with and without the prefill.

  recover_prefill  recover at its alpha chosen on dev (generations/recover/chosen.json), with the forced start
  lape_prefill     lape at its configuration chosen on dev (generations/lape/chosen.json), with the forced start

Neither is tuned again: like instruction_steer_prompt_prefill, each reuses the setting of its arm without the prefill.
Both methods steer every position as published (the prompt, and every answer token), so the forced start, a part of
the answer, is steered too (our prompt-only steering leaves it alone because it steers the prompt only). The language
is judged on the continuation only (the forced start removed), the correctness on the whole answer, as in
prompt_variants.py. Run on the test items of the 99 held-out pairs, like recover and lape; prompts, decoding (greedy,
at most 2048 new tokens) and batching are those of generate_pairs.py.

Tasks per model, shared by any number of workers through claim files (results/<model>/generations/claims/<arm>/):
  test      one unit per arm and held-out pair -> generations/<arm>/test/<arm>_<S>-<T>.jsonl
  analyse   (with --main, once every unit exists) the mean success, accuracy and in-T rate over the held-out pairs and
            the success per pair of these arms and those they are compared with -> results/<model>/baselines_prefill.json
The paired tests against the other arms are main_tests.py's.

Usage: XL_MODEL=<model> python baselines_prefill.py work [--main]   (baselines_prefill.sh runs MGSM and MMLU-ProX)
       XL_MODEL=<model> python baselines_prefill.py analyse
`work` exits 0 if nothing is left for it (with --main: only once the analysis exists), 2 if it did some work, 3 if
units are still running on other workers (--main only).
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mgsm_steering"))
sys.path.insert(0, str(HERE.parent / "lape"))
from generate_pairs import COT, GEN, KEY, MODEL, MODELS, PAIRS, RES, TUNE, Model, continuation, prompt, split  # noqa: E402
from recover import Claim, status, write_rows  # noqa: E402
from tasks import MGSM  # noqa: E402

ARMS = ("recover_prefill", "lape_prefill")
HELD = tuple(p for p in PAIRS if p not in TUNE)
OUT = RES / "baselines_prefill.json"
# the arms reported with them: generate_pairs.py's test runs, recover.py's and lape.py's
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
        mu = torch.load(GEN / "recover" / "vectors.pt")
        kw, extra = (dict(vecs=[mu[tgt] - mu[src]] * len(test), recover=dict(alpha=ch["alpha"], restore_norm=True)),
                     dict(layer="all", alpha=ch["alpha"], restore_norm=True))
    else:
        import neurons
        kw = dict(vecs=[(src, tgt)] * len(test), lape=neurons.setting(MODEL, ch))
        extra = dict(layer="all", method=ch["method"], deactivate=ch["deactivate"], ratio=ch["ratio"])
    res = M.generate(texts, prefix=prefix, **kw)
    task = MGSM()
    # response = the forced start + the continuation (scored on the whole), n_tokens counts the continuation
    return [dict(id=r["id"], src=src, tgt=tgt, lang=tgt, arm=arm, **extra, prompt_only=False, answer=r["answer"],
                 pred=task.parse(out), system=None, input=x, response=out, n_tokens=k, capped=c, forced=COT[tgt])
            for r, x, (out, k, c, _) in zip(test, texts, res)]


def work(main):
    M, did = None, False
    while True:
        st = [(t, a, p, GEN / "claims" / a / t.replace("/", "_")) for t, a, p in units()]
        free = [(t, a, p, c) for t, a, p, c in st if status(path(a, p), c) == "free"]
        if not free:
            break
        t, arm, p, cpath = free[0]
        if M is None:
            M = Model(MODELS[MODEL]["hf"])  # loaded before claiming: loading can take minutes
        c = Claim(cpath)
        if not c.take():
            time.sleep(1)
            continue
        try:
            t0 = time.time()
            rows = run_unit(M, arm, p)
            write_rows(path(arm, p), rows)
            acc = sum(r["pred"] is not None and abs(r["pred"] - r["answer"]) < 1e-6 for r in rows) / len(rows)
            print(f"{MODEL} {t}: acc {acc:.2f} capped {sum(r['capped'] for r in rows)} ({time.time() - t0:.0f} s) | "
                  f"{rows[0]['response'][:60]!r}", flush=True)
            did = True
        finally:
            c.release()
    if did:
        return 2
    if not main:
        return 0
    if not all(path(a, p).exists() for _, a, p in units()):
        return 3
    if not OUT.exists():
        analyse()
    return 0


def analyse():
    from analyse import load, score  # noqa: E402  (../mgsm_steering/analyse.py; loads fastText)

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
    tmp = OUT.with_name(f".{OUT.name}.tmp")
    tmp.write_text(json.dumps(out, indent=1) + "\n")
    tmp.rename(OUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("work", "analyse"))
    ap.add_argument("--main", action="store_true", help="work: wait for every unit, then the analysis")
    a = ap.parse_args()
    if a.stage == "analyse":
        analyse()
    else:
        sys.exit(work(a.main))


if __name__ == "__main__":
    main()
