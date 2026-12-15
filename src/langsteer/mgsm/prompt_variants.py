"""More prompt baselines against the default instruction, on test: the instruction written in T
(instruction_target), the instruction before the question (instruction_first) and the instruction with the answer
started by "Let's think step by step." in T (instruction_prefill), and that start added to POLS
(instruction_steer_prompt_prefill, at POLS's setting chosen on dev; the forced start is part of the answer, so it is
not steered); prompts in langsteer.mgsm. The language of the prefilled arms is judged on the continuation only (the
forced start removed), their correctness on the whole answer.

They have no settings, so they are not selected on dev: each is compared directly with the instruction, by the
measures of langsteer.mgsm.steering (an exact McNemar test on per-item success within each pair; means over the tuning,
held-out and all pairs; held-out pairs significantly better / worse, uncorrected and Holm-corrected), and with the failure counts of
langsteer.mgsm.robustness (held-out pairs with success below 0.10 and 0.30). The instruction and POLS are listed for
reference, from the same test files (langsteer.mgsm.steering, which must have run).

Stages (`work`, after mgsm.steering): the arms (--arms, default all) on the test items of all 110 pairs, one task per
arm and pair -> generations/test/<arm>_<S>-<T>.jsonl; then the comparison -> results/<model>/prompt_variants.json.

Usage: python -m langsteer.run --models <model> --gpus <n> mgsm.prompt_variants work [--arms a,b]
       python -m langsteer.run --models <model> mgsm.prompt_variants analyse [--arms a,b]
"""
import argparse
import sys

from langsteer import pipeline
from langsteer.judge import load, score, success
from langsteer.mgsm import HELD, KEY, PAIRS, TUNE, continuation, split
from langsteer.mgsm.robustness import THRESHOLDS
from langsteer.mgsm.steering import COLS, GEN, RES, STEERED_PROMPT_ARMS, better_worse, chosen, correct, model, unit_task
from langsteer.stats import mcnemar

PROMPT_ARMS = ("instruction_target", "instruction_first", "instruction_prefill", "instruction_steer_prompt_prefill")


def units(arms):
    """{unit name: (arm, layer, alpha, [(row, src, tgt)])}: the arms on the test items of every pair."""
    ch = chosen()["instruction_steer_prompt"]
    setting = lambda arm: (ch["layer"], ch["alpha"]) if arm in STEERED_PROMPT_ARMS else (None, None)
    test = split()["test"]
    return {f"{arm}_{KEY[p]}": (arm, *setting(arm), [(r, *p) for r in test]) for arm in arms for p in PAIRS}


def stages(arms):
    return [pipeline.Stage("prompts", lambda: [unit_task("prompts", n, u, folder="test")
                                               for n, u in units(arms).items()]),
            pipeline.Stage("analyse", lambda: [pipeline.Task("analyse", RES / "prompt_variants.json",
                                                             lambda: analyse(arms), gpu=False)], gpu=False)]


def analyse(prompt_arms):
    ARMS = ("instruction",) + prompt_arms + ("instruction_steer_prompt",)
    T = GEN / "test"
    if missing := [n for n in units(prompt_arms) if not (T / f"{n}.jsonl").exists()]:
        sys.exit(f"{len(missing)} units are missing (e.g. {missing[0]}): run mgsm.prompt_variants work")
    test = {}
    for p in PAIRS:
        k = KEY[p]
        # the language judged on what the model generated (without a forced start), the answer on all of it
        rows = {arm: [dict(r, response=continuation(r)) for r in load(T / f"{arm}_{k}.jsonl")] for arm in ARMS}
        base = [success(r) for r in rows["instruction"]]
        test[k] = {}
        for arm in ARMS:
            d = test[k][arm] = score(rows[arm])
            if arm != "instruction":
                assert [r["id"] for r in rows[arm]] == [r["id"] for r in rows["instruction"]]
                n01, n10, pv = mcnemar(base, [success(r) for r in rows[arm]])
                d.update(gained=n01, lost=n10, p=pv)
    groups = {"tuning": TUNE, "held_out": HELD, "all": PAIRS}
    means = {g: {arm: {c: sum(test[KEY[p]][arm][c] for p in ps) / len(ps) for c in COLS} for arm in ARMS}
             for g, ps in groups.items()}
    held = [test[KEY[p]] for p in HELD]
    for arm in ARMS[1:]:
        correct([d[arm] for d in held])
    bw = {arm: better_worse([d[arm] for d in held]) for arm in ARMS[1:]}
    below = {arm: {str(x): sum(d[arm]["success"] < x for d in held) for x in THRESHOLDS} for arm in ARMS}

    print(f"== mean over the {len(HELD)} held-out pairs")
    print(f"{'':26}" + "".join(f"{c:>9}" for c in COLS) + "   better / worse (Holm)   " +
          "   ".join(f"< {x}" for x in THRESHOLDS))
    for arm in ARMS:
        sig = (f"{bw[arm]['p'][0]:>7} / {bw[arm]['p'][1]:<3} ({bw[arm]['p_holm'][0]} / {bw[arm]['p_holm'][1]})".ljust(22)
               if arm in bw else " " * 22)
        print(f"{arm:26}" + "".join(f"{means['held_out'][arm][c]:>9.3f}" for c in COLS) + f"   {sig}   " +
              "".join(f"{below[arm][str(x)]:>7}" for x in THRESHOLDS))
    pipeline.write_json(RES / "prompt_variants.json",
                        dict(arms=ARMS, means=means, better_worse=bw, below=below, test=test))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("work", "analyse"))
    ap.add_argument("--arms", default=",".join(PROMPT_ARMS), help="comma-separated arms of PROMPT_ARMS")
    a = ap.parse_args()
    arms = tuple(a.arms.split(","))
    assert set(arms) <= set(PROMPT_ARMS), arms
    if a.stage == "work":
        sys.exit(pipeline.work(stages(arms), GEN / "claims" / "prompt_variants", prepare=model))
    analyse(arms)


if __name__ == "__main__":
    main()
