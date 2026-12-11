"""The prompt span of our steering on cross-lingual MGSM: instruction_steer_prompt (the vector added at every
position from the start of the user message through the last prompt token) against the same vector added at the
last prompt position only (instruction_steer_last: the last token of the chat template's assistant header, the
position the first answer token is predicted from and the logit lens of logit_lens.py reads), everything else as in
generate_pairs.py (the instruction prompt, the vectors of generations/vectors.pt, greedy decoding, at most 2048 new
tokens, scoring).

The arm is tuned on its own: (layer, alpha) on the dev items of the 11 tuning pairs, over the layer grid of
generate_pairs.py and its alpha grid, extended by EXTEND doublings of the largest alpha while the best alpha is the
largest (single-position steering may need a larger alpha); chosen by the rule of analyse_pairs.py (highest mean
success, ties to the smaller alpha, then the earlier layer). It is then run on the test items of the 99 held-out
pairs at its chosen setting and, if that differs, at the setting chosen for instruction_steer_prompt.

Tasks per model, shared by any number of workers through claim files (recover.py's Claim) under
results/<model>/generations/claims/instruction_steer_last/:
  dev       one unit per (layer, alpha) over the 11 tuning pairs -> generations/instruction_steer_last/dev/
  select    -> generations/instruction_steer_last/chosen.json
  test      one unit per setting and held-out pair -> generations/instruction_steer_last/test/
  analyse   against instruction_steer_prompt's test runs -> results/<model>/last_token.json

Usage: XL_MODEL=<model> python last_token.py check     # the steered token of one prompt (tokenizer only)
       XL_MODEL=<model> python last_token.py work [--main]   (last_token.sh runs workers over all models)
       XL_MODEL=<model> python last_token.py analyse   # login node
`work` exits as recover.py's: 0 if the model has nothing left (with --main: only once its analysis exists), 2 if it
did some work, 3 if work is pending on other workers.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mgsm_steering"))
from generate import ALPHAS, chat  # noqa: E402
from generate_pairs import GEN, KEY, LAYERS, MODEL, MODELS, PAIRS, RES, TUNE, Model, prompt, split  # noqa: E402
from native_tests import N_BOOT, SEED, ci, fmt  # noqa: E402
from recover import Claim, status, write_rows  # noqa: E402
from tasks import MGSM  # noqa: E402

ARM, POLS = "instruction_steer_last", "instruction_steer_prompt"
EXTEND = 2  # doublings added at once when the best dev alpha is the largest of the grid
MAX_ALPHA = 2 ** 10
FAIL = 0.10  # instruction success on test below this: a failing pair, as in prefill.py
HELD = tuple(p for p in PAIRS if p not in TUNE)
OUT, CLAIMS = GEN / ARM, GEN / "claims" / ARM


def dev_path(layer, alpha):
    return OUT / "dev" / f"{ARM}_L{layer}_a{alpha}.jsonl"


def test_path(layer, alpha, p):
    return OUT / "test" / f"{ARM}_L{layer}_a{alpha}_{KEY[p]}.jsonl"


_dev_means = {}


def dev_mean(layer, alpha):
    """Mean dev success of (layer, alpha) over the 11 tuning pairs."""
    if (layer, alpha) not in _dev_means:
        from analyse import load, score  # noqa: E402  (../mgsm_steering/analyse.py; loads fastText)
        rows = load(dev_path(layer, alpha))
        keys = [KEY[p] for p in TUNE]
        by = {k: [r for r in rows if KEY[(r["src"], r["tgt"])] == k] for k in keys}
        _dev_means[layer, alpha] = sum(score(by[k])["success"] for k in keys) / len(keys)
    return _dev_means[layer, alpha]


def best(grid):
    return min(grid, key=lambda k: (-round(dev_mean(*k), 9), k[1], k[0]))


def alphas():
    """The alpha grid so far: ALPHAS, extended while every dev unit of it exists and the best alpha is the largest."""
    g = list(ALPHAS)
    while all(dev_path(l, a).exists() for l in LAYERS for a in g):
        if best([(l, a) for l in LAYERS for a in g])[1] == g[-1] and g[-1] < MAX_ALPHA:
            g += [g[-1] * 2 ** k for k in range(1, EXTEND + 1)]
        else:
            break
    return tuple(g)


def dev_units():
    items = [(r, s, t) for s, t in TUNE for r in split()["dev"]]
    return {dev_path(l, a).stem: (l, a, items) for l in LAYERS for a in alphas()}


def settings():
    """The test settings: the chosen one and, if different, instruction_steer_prompt's."""
    c = json.loads((OUT / "chosen.json").read_text())
    return list(dict.fromkeys([(c["layer"], c["alpha"]), (c["pols"]["layer"], c["pols"]["alpha"])]))


def test_units():
    test = split()["test"]
    return {test_path(l, a, p).stem: (l, a, [(r, *p) for r in test]) for l, a in settings() for p in HELD}


def run_unit(M, mu, layer, alpha, items):
    texts = [prompt("instruction", r, s, t) for r, s, t in items]
    res = M.generate(texts, layer, [alpha * (mu[t][layer] - mu[s][layer]) for _, s, t in items], prompt_only=True,
                     last_only=True)
    task = MGSM()
    return [dict(id=r["id"], src=s, tgt=t, lang=t, arm=ARM, layer=layer, alpha=alpha, prompt_only=True,
                 last_only=True, answer=r["answer"], pred=task.parse(out), system=None, input=x, response=out,
                 n_tokens=k, capped=c)
            for (r, s, t), x, (out, k, c) in zip(items, texts, res)]


def select():
    grid = [(l, a) for l in LAYERS for a in alphas()]
    layer, alpha = best(grid)
    pols = json.loads((GEN / "chosen.json").read_text())[POLS]
    out = dict(layer=layer, alpha=alpha, mean_success=dev_mean(layer, alpha),
               pols=dict(layer=pols["layer"], alpha=pols["alpha"], mean_success_pols=pols["mean_success"],
                         mean_success_last=dev_mean(pols["layer"], pols["alpha"])),
               grid=[dict(layer=l, alpha=a, mean_success=dev_mean(l, a)) for l, a in grid])
    print(f"{MODEL}: dev mean success of {ARM} (rows: layer, columns: alpha)")
    print("      " + "".join(f"{a:>8}" for a in alphas()))
    for l in LAYERS:
        print(f"{l:>6}" + "".join(f"{dev_mean(l, a):8.3f}" for a in alphas()))
    print(f"chosen L{layer} a{alpha} ({out['mean_success']:.3f}); {POLS} chosen L{pols['layer']} a{pols['alpha']} "
          f"({pols['mean_success']:.3f}), {ARM} there {out['pols']['mean_success_last']:.3f}", flush=True)
    write_rows_json(OUT / "chosen.json", out)


def write_rows_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    tmp.rename(path)


def tasks():
    seq = [(f"dev/{n}", OUT / "dev" / f"{n}.jsonl") for n in dev_units()]
    if all(o.exists() for _, o in seq):
        seq.append(("select", OUT / "chosen.json"))
        if (OUT / "chosen.json").exists():
            seq += [(f"test/{n}", OUT / "test" / f"{n}.jsonl") for n in test_units()]
    st = [(t, o, CLAIMS / t.replace("/", "_"), status(o, CLAIMS / t.replace("/", "_"))) for t, o in seq]
    free = [(t, o, c) for t, o, c, s in st if s == "free"]
    done = seq[-1][0].startswith("test/") and all(s == "done" for *_, s in st)
    return free, done


def work(main):
    M, mu, did = None, None, False
    while True:
        free, done = tasks()
        if not free:
            break
        t, out, cpath = free[0]
        c = Claim(cpath)
        if t != "select" and M is None:
            M = Model(MODELS[MODEL]["hf"])  # loaded before claiming: loading can take minutes
        if not c.take():
            time.sleep(1)
            continue
        try:
            if t == "select":
                select()
            else:
                stage, name = t.split("/")
                mu = mu or torch.load(GEN / "vectors.pt")
                layer, alpha, items = (dev_units() if stage == "dev" else test_units())[name]
                t0 = time.time()
                rows = run_unit(M, mu, layer, alpha, items)
                write_rows(out, rows)
                acc = sum(r["pred"] is not None and abs(r["pred"] - r["answer"]) < 1e-6 for r in rows) / len(rows)
                print(f"{MODEL} {t}: acc {acc:.2f} capped {sum(r['capped'] for r in rows)} "
                      f"({time.time() - t0:.0f} s) | {rows[0]['response'][:60]!r}", flush=True)
            did = True
        finally:
            c.release()
    if did:
        return 2
    free, done = tasks()
    return 0 if done else 3


def check():
    """The token at the steered index of one test prompt, and the indices steered by instruction_steer_prompt."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS[MODEL]["hf"])
    r, (s, t) = split()["test"][0], HELD[0]
    text = prompt("instruction", r, s, t)
    p = chat(tok, [text])[0]
    ids = tok(p, add_special_tokens=False).input_ids
    pre = len(tok(p[:p.index(text)], add_special_tokens=False).input_ids)  # as in Model.generate
    last = len(ids) - 1  # Model._batch: start = stop - 1, stop the end of the prompt (no forced start)
    print(f"{MODEL}: {len(ids)} prompt tokens; {POLS} steers {pre}..{last} (first: {tok.decode(ids[pre:pre + 3])!r}); "
          f"{ARM} steers {last}: {tok.convert_ids_to_tokens(ids[last])!r}; the prompt ends with "
          f"{tok.decode(ids[-6:])!r}; the logit lens reads index -1 = {last}")


def analyse():
    from analyse import holm, load, mcnemar, score, success  # noqa: E402
    c = json.loads((OUT / "chosen.json").read_text())
    summary = json.loads((RES / "summary.json").read_text())["test"]
    failing = [p for p in HELD if summary[KEY[p]]["instruction"]["success"] < FAIL]
    rows = {(POLS, p): load(GEN / "test" / f"{POLS}_{KEY[p]}.jsonl") for p in HELD}
    for l, a in settings():
        rows.update({((l, a), p): load(test_path(l, a, p)) for p in HELD})
    ids = [r["id"] for r in rows[POLS, HELD[0]]]
    assert all([r["id"] for r in v] == ids for v in rows.values())
    n = len(ids)
    boot = np.random.default_rng(SEED).integers(0, n, (N_BOOT, n))
    ok = {k: np.array([success(r) for r in v], dtype=float) for k, v in rows.items()}
    sc = {k: score(v) for k, v in rows.items()}
    item = lambda arm, ps: np.mean([ok[arm, p] for p in ps], axis=0)
    out = dict(chosen=c, held_out_pairs=[KEY[p] for p in HELD], failing_pairs=[KEY[p] for p in failing],
               n_boot=N_BOOT, seed=SEED, arms={}, compare={})
    names = {POLS: POLS, **{(l, a): f"{ARM}_L{l}_a{a}" for l, a in settings()}}
    for arm, name in names.items():
        out["arms"][name] = {m: float(np.mean([sc[arm, p][m] for p in HELD])) for m in ("success", "accuracy", "in_lang")} \
            | {"success_ci": ci(item(arm, HELD), boot), "failing_success_ci": ci(item(arm, failing), boot)}
    print(f"{MODEL}: MGSM test, {len(HELD)} held-out pairs ({len(failing)} failing)")
    for name, m in out["arms"].items():
        print(f"  {name:32} success {fmt(m['success_ci'])}  in T {m['in_lang']:.3f}  acc {m['accuracy']:.3f}  "
              f"failing {fmt(m['failing_success_ci'])}")
    for arm, name in names.items():
        if arm == POLS:
            continue
        per = [mcnemar([bool(x) for x in ok[arm, p]], [bool(x) for x in ok[POLS, p]]) for p in HELD]  # (POLS only, last only, p)
        adj = holm([x[2] for x in per])
        d = out["compare"][f"{POLS} - {name}"] = dict(
            diff_ci=ci(item(POLS, HELD) - item(arm, HELD), boot),
            failing_diff_ci=ci(item(POLS, failing) - item(arm, failing), boot),
            pairs_better_worse_holm=[sum(q < .05 and g > l for (g, l, _), q in zip(per, adj)),
                                     sum(q < .05 and g < l for (g, l, _), q in zip(per, adj))])
        print(f"  {POLS} - {name}: {fmt(d['diff_ci'], '+')}; failing {fmt(d['failing_diff_ci'], '+')}; "
              f"pairs better/worse (Holm) {d['pairs_better_worse_holm']}")
    write_rows_json(RES / "last_token.json", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "work", "analyse"))
    ap.add_argument("--main", action="store_true")
    a = ap.parse_args()
    if a.cmd == "check":
        check()
    elif a.cmd == "analyse":
        analyse()
    else:
        sys.exit(work(a.main))


if __name__ == "__main__":
    main()
