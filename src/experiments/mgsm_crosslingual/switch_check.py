"""How many answers counted as in T contain a line in another language, not only English (CPU, minutes).

The in-T rule (../mgsm_steering/analyse.py, judge) rejects an answer whose lines of >= 5 words include one labelled
English with p > 0.5, but not one labelled S or another language. Here, for the MGSM test answers of the 99
held-out pairs that pass the rule, a line of >= 5 words (counted with the splitter of the line's label, or of T)
labelled a language other than T with p > 0.5 is flagged, split into a line in S and a line in a third language.
Reported per model and arm: the in-T answers that are flagged, and success when the flagged answers are failed too.

Usage: python src/experiments/mgsm_crosslingual/switch_check.py  ->  results/switch_check.json (+ examples printed)
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mgsm_steering"))
from analyse import ANSWER_LINE, correct, judge, letters, lid, load, words  # noqa: E402

MODELS = ["llama-3.1-8b", "qwen3-8b", "qwen3-32b", "gemma3-12b"]
ARMS = {"instruction": "test/instruction_{}.jsonl", "pols": "test/instruction_steer_prompt_{}.jsonl",
        "recover": "recover/test/recover_{}.jsonl"}
SPLIT = {"zh", "ja", "th"}  # languages without spaces between words


def foreign_line(response, src, tgt):
    """'S', 'other' or None: the first line of >= 5 words labelled neither T nor English (that is already
    rejected) with p > 0.5."""
    for raw in ANSWER_LINE.sub("", response).split("\n"):
        line = " ".join(letters(raw).split())
        if not line:
            continue
        label, p = lid(line)
        if label in (tgt, "en") or p <= 0.5:
            continue
        n = max(len(words(tgt)(line)), len(words(label if label in SPLIT else "xx")(line)))
        if n >= 5:
            return "S" if label == src else "other"
    return None


def pair_counts(args):
    model, arm, pair = args
    src, tgt = pair.split("-")
    rows = load(HERE / "results" / model / "generations" / ARMS[arm].format(pair))
    out = dict(n=len(rows), success=0, in_t=0, flag_S=0, flag_other=0, success_flagged=0, examples=[])
    for r in rows:
        in_t = judge(r["response"], r["lang"])[0]
        ok = in_t and correct(r)
        out["success"] += ok
        if not in_t:
            continue
        out["in_t"] += 1
        f = foreign_line(r["response"], src, tgt)
        if f:
            out["flag_" + f] += 1
            out["success_flagged"] += ok
            if len(out["examples"]) < 2:
                out["examples"].append(dict(pair=pair, id=r["id"], kind=f, response=r["response"][:600]))
    return model, arm, out


def main():
    jobs = []
    for m in MODELS:
        held = json.loads((HERE / "results" / m / "recover.json").read_text())["held_out_pairs"]
        jobs += [(m, a, p) for a in ARMS for p in held]
    total, examples = {}, []
    with ProcessPoolExecutor(len(os.sched_getaffinity(0))) as ex:  # the job's CPUs, not the node's
        for m, a, c in ex.map(pair_counts, jobs, chunksize=4):
            t = total.setdefault(m, {}).setdefault(a, dict.fromkeys(
                ("n", "success", "in_t", "flag_S", "flag_other", "success_flagged"), 0))
            for k in t:
                t[k] += c[k]
            for e in c["examples"]:  # the first 3 per model, arm and kind
                if sum((x["model"], x["arm"], x["kind"]) == (m, a, e["kind"]) for x in examples) < 3:
                    examples.append(dict(model=m, arm=a, **e))
    print(f"{'model':14}{'arm':13}{'in T':>7}{'flag S':>8}{'flag 3rd':>9}{'success':>9}{'strict':>8}")
    for m, arms in total.items():
        for a, t in arms.items():
            t["flagged_share_of_in_t"] = (t["flag_S"] + t["flag_other"]) / t["in_t"]
            t["success_rate"] = t["success"] / t["n"]
            t["success_strict"] = (t["success"] - t["success_flagged"]) / t["n"]
            print(f"{m:14}{a:13}{100 * t['in_t'] / t['n']:7.1f}{100 * t['flag_S'] / t['in_t']:8.2f}"
                  f"{100 * t['flag_other'] / t['in_t']:9.2f}{100 * t['success_rate']:9.1f}{100 * t['success_strict']:8.1f}")
    (HERE / "results" / "switch_check.json").write_text(json.dumps(dict(totals=total, examples=examples), indent=1) + "\n")


if __name__ == "__main__":
    main()
