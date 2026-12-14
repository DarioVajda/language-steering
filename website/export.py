"""Export the data of the project page (website/index.html) from the experiment results: real answers of
Llama-3.1-8B for the steering demo, per-pair success, the strength trade-off and the logit lens. CPU, about a minute
(the language of each demo answer is judged with fastText, as in the paper).

Usage: python -m experiments.mgsm.strength_tradeoff && python website/export.py   ->  website/static/data/*.json
"""
import json
from pathlib import Path

from pols.judge import correct, judge, load
from pols.languages import INSTRUCTION, LANGS, NAMES, SELF_NAME
from pols.mgsm import split
from pols.paths import EXPERIMENTS

OUT = Path(__file__).resolve().parent / "static" / "data"
MGSM = EXPERIMENTS / "mgsm" / "results"
MODELS = {"llama-3.1-8b": "Llama-3.1-8B", "qwen3-8b": "Qwen3-8B", "qwen3-32b": "Qwen3-32B", "gemma3-12b": "Gemma-3-12B"}
DEMO_MODEL, N_ITEMS, MAX_CHARS = "llama-3.1-8b", 4, 1600
FIRST = "mgsm-0168"  # the paper figure's question; the demo opens on it, Spanish -> English
ARMS = {"i": "instruction", "p": "instruction_steer_prompt"}
PAIRS = [f"{s}-{t}" for s in LANGS for t in LANGS if s != t]


def r3(x):
    return round(x, 3)


def answer(r):
    """[response, predicted number, in T, correct], the response cut at MAX_CHARS."""
    text = r["response"] if len(r["response"]) <= MAX_CHARS else r["response"][:MAX_CHARS] + " […]"
    return [text, r["pred"], judge(r["response"], r["lang"])[0], correct(r)]


def demo():
    """The paper figure's question, then the test items on which the instruction alone most often answers in the
    wrong language while POLS succeeds: the demo shows what goes wrong; the page gives every pair's success over all
    200 items next to it."""
    gen = MGSM / DEMO_MODEL / "generations" / "test"
    rows = {(a, p): {r["id"]: r for r in load(gen / f"{arm}_{p}.jsonl")} for a, arm in ARMS.items() for p in PAIRS}
    native = {t: {r["id"]: r for r in load(gen / f"native_{t}.jsonl")} for t in LANGS}
    test = split()["test"]

    def wins(i):
        return sum(not judge(rows["i", p][i]["response"], rows["i", p][i]["lang"])[0]
                   and correct(rows["p", p][i]) and judge(rows["p", p][i]["response"], rows["p", p][i]["lang"])[0]
                   for p in PAIRS)
    first = next(r for r in test if r["id"] == FIRST)
    items = [first] + sorted((r for r in test if r["id"] != FIRST), key=lambda r: (-wins(r["id"]), r["id"]))[:N_ITEMS]
    return {
        "model": MODELS[DEMO_MODEL], "langs": LANGS, "names": {"en": "English", **NAMES}, "self": SELF_NAME,
        "instruction": INSTRUCTION,
        "items": [{"id": r["id"], "answer": r["answer"], "question": {L: r["text"][L]["question"] for L in LANGS},
                   "pairs": {p: {a: answer(rows[a, p][r["id"]]) for a in ARMS} for p in PAIRS},
                   "native": {t: answer(native[t][r["id"]]) for t in LANGS}} for r in items]}


def pairs():
    """Test success per pair: instruction (i), ReCoVeR (r), LAPE (l), POLS (p) and the native question in T (n). The
    baselines were run on the 99 held-out pairs only (their strength was tuned on the 11 tuning pairs); their success
    is the instruction's plus their paired gain, (gained - lost) / n, as stored by their analyses."""
    out = {"models": {}}
    for m, name in MODELS.items():
        summary = json.loads((MGSM / m / "summary.json").read_text())
        test, out["tuning"] = summary["test"], summary["tuning_pairs"]
        base = {}
        for b in ("recover", "lape"):
            per_pair = json.loads((MGSM / m / f"{b}.json").read_text())["comparisons"][f"{b}-instruction"]["per_pair"]
            base[b] = {p: test[p]["instruction"]["success"] + (v["gained"] - v["lost"]) / test[p]["instruction"]["n"]
                       for p, v in per_pair.items()}
        out["models"][name] = {p: {"i": r3(test[p]["instruction"]["success"]),
                                   "r": r3(base["recover"][p]) if p in base["recover"] else None,
                                   "l": r3(base["lape"][p]) if p in base["lape"] else None,
                                   "p": r3(test[p]["instruction_steer_prompt"]["success"]),
                                   "n": r3(test[p]["native"]["success"])} for p in PAIRS}
    return out


def tradeoff():
    """Dev means over the tuning pairs along each method's strength grid (experiments.mgsm.strength_tradeoff)."""
    d = json.loads((MGSM / "strength_tradeoff.json").read_text())
    out = {}
    for m, name in MODELS.items():
        res = {"instruction": {k: r3(v) for k, v in d[m]["instruction"].items() if k in ("success", "in_lang", "accuracy")}}
        for method, prefix in (("recover", "recover a="), ("pols", "pols L")):
            res[method] = [{"alpha": float(k.split("a=")[1]), **{x: r3(v[x]) for x in ("success", "in_lang", "accuracy")}}
                           for k, v in d[m].items() if k.startswith(prefix)]
        out[name] = res
    return out


def lens():
    """Logit lens at the last prompt position: the typical probability (exp of the mean log) of a first answer token
    in T, in S and in English, per layer, with its 95% interval, over the held-out pairs where the instruction fails
    (success < 0.10, the paper's figure) and over all held-out pairs."""
    out = {}
    for m, name in MODELS.items():
        d = json.loads((MGSM / m / "logit_lens_top5.json").read_text())
        out[name] = {"n_pairs": {g: d["n_pairs"][g] for g in ("failing", "held_out")}}
        for g in ("failing", "held_out"):
            out[name][g] = {a: {k: [[round(x, 3) for x in v] for v in d["arms"][arm][g][k]] for k in ("T", "S", "E")}
                            for a, arm in (("instruction", "instruction"), ("pols", "instruction_steer_prompt"),
                                           ("native", "native")) if arm in d["arms"]}  # the native reference: Llama only
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, f in (("demo", demo), ("pairs", pairs), ("tradeoff", tradeoff), ("lens", lens)):
        (OUT / f"{name}.json").write_text(json.dumps(f(), ensure_ascii=False, separators=(",", ":")))
        print(name, (OUT / f"{name}.json").stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
