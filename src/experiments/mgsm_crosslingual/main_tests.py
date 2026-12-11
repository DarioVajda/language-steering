"""Paired tests between the arms of the paper's main table on MGSM (test, the held-out pairs), as in lape.py's
analysis: per held-out pair an exact McNemar test on per-item success, Holm-corrected over the pairs (pairs
significantly better / worse), and the mean success difference over the held-out pairs with a 95% percentile CI from
a bootstrap over questions (native_tests.N_BOOT resamples, seed native_tests.SEED). The same bootstrap, with the same
resampled questions, gives the mean success difference over the failing pairs (held-out pairs whose instruction success
on test is below FAIL, as in prefill.py, from summary.json). Every pair translates the same questions, so a resample draws question
ids and applies them to every pair and arm alike. The language of the prefilled arms
is judged on the continuation only (the forced start removed), their correctness on the whole answer, as in
prompt_variants.py.

Usage: XL_MODEL=<model> python src/experiments/mgsm_crosslingual/main_tests.py   # -> results/<model>/main_tests.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mgsm_steering"))
from analyse import holm, load, mcnemar, success  # noqa: E402
from generate_pairs import GEN, KEY, MODEL, PAIRS, RES, TUNE, continuation  # noqa: E402
from native_tests import N_BOOT, SEED, ci, fmt  # noqa: E402

HELD = tuple(p for p in PAIRS if p not in TUNE)
FAIL = 0.10  # instruction success on test below this: a failing pair, as in prefill.py
POLS, POLS_PF, PF = "instruction_steer_prompt", "instruction_steer_prompt_prefill", "instruction_prefill"
COMPARE = ((POLS_PF, PF), (POLS_PF, POLS), (POLS_PF, "recover"), (POLS_PF, "lape"),
           (POLS, PF), (PF, "recover"), (PF, "lape"),
           # the baselines with the prefill (baselines_prefill.py)
           ("recover_prefill", "recover"), ("lape_prefill", "lape"),
           (POLS_PF, "recover_prefill"), (POLS_PF, "lape_prefill"))


def rows(arm, p):
    k = KEY[p]
    f = {a: GEN / a / "test" / f"{a}_{k}.jsonl"
         for a in ("recover", "lape", "recover_prefill", "lape_prefill")}.get(arm, GEN / "test" / f"{arm}_{k}.jsonl")
    return [dict(r, response=continuation(r)) for r in load(f)]


def main():
    arms = sorted({a for c in COMPARE for a in c})
    ok, ids = {}, None
    for p in HELD:
        for a in arms:
            rs = rows(a, p)
            ids = ids or [r["id"] for r in rs]
            assert [r["id"] for r in rs] == ids, (a, p)
            ok[a, p] = np.array([success(r) for r in rs], dtype=bool)
    boot = np.random.default_rng(SEED).integers(0, len(ids), (N_BOOT, len(ids)))
    mean = {a: np.mean([ok[a, p] for p in HELD], axis=0) for a in arms}
    summary = json.loads((RES / "summary.json").read_text())["test"]
    failing = [p for p in HELD if summary[KEY[p]]["instruction"]["success"] < FAIL]
    mean_failing = {a: np.mean([ok[a, p] for p in failing], axis=0) for a in arms}
    out = {"held_out_pairs": [KEY[p] for p in HELD], "failing_pairs": [KEY[p] for p in failing],
           "n_boot": N_BOOT, "seed": SEED, "compare": {}}
    print(f"{MODEL}: MGSM, {len(HELD)} held-out pairs ({len(failing)} failing), {len(ids)} questions each")
    for x, y in COMPARE:
        tests = [mcnemar(ok[y, p].tolist(), ok[x, p].tolist()) for p in HELD]  # (x only, y only, p)
        adj = holm([t[2] for t in tests])
        d = out["compare"][f"{x} vs {y}"] = {
            "diff_ci": ci(mean[x] - mean[y], boot),
            "failing_diff_ci": ci(mean_failing[x] - mean_failing[y], boot),
            "pairs_higher": sum(t[0] > t[1] for t in tests), "pairs_lower": sum(t[0] < t[1] for t in tests),
            "better_worse": {k: [sum(q < 0.05 and t[0] > t[1] for t, q in zip(tests, v)),
                                 sum(q < 0.05 and t[0] < t[1] for t, q in zip(tests, v))]
                             for k, v in (("p", [t[2] for t in tests]), ("p_holm", adj))},
            "per_pair": {KEY[p]: dict(only_x=int(t[0]), only_y=int(t[1]), p=t[2], p_holm=q)
                         for p, t, q in zip(HELD, tests, adj)}}
        bw = d["better_worse"]
        print(f"  {x} - {y}: {fmt(d['diff_ci'], '+')}; higher on {d['pairs_higher']}, lower on {d['pairs_lower']}; "
              f"significant better/worse {bw['p'][0]}/{bw['p'][1]} (Holm {bw['p_holm'][0]}/{bw['p_holm'][1]}); "
              f"failing pairs {fmt(d['failing_diff_ci'], '+')}")
    (RES / "main_tests.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
