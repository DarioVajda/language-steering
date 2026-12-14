"""The samples of the metric audit (judge.py labels them, analyse.py compares the labels with our metrics).

lang    MGSM test responses for the language check (../mgsm_steering/analyse.py judge): drawn at random, per target
        language T, from every response to a held-out pair of the four models and five methods of the paper's main
        table without prefill (instruction, best prompt, ReCoVeR, LAPE, POLS), N_LANG[T] per T. Each keeps our
        decisions: correct, in_t (the metric) and strict_in_t (also no line of >= 5 words in another language, p > 0.5).
parser  Llama-3.1-8B's MMLU-ProX test responses for the answer parser (../mmlu_prox/pilot.py letter): the same
        methods and pairs, drawn at random within each route of the parser (boxed, cue, text, last, multi, none),
        N_PARSER[route] per route; the size of each route's pool is kept, for the population estimates.

Usage: python src/experiments/validation/sample.py   ->  results/sample_lang.jsonl, results/sample_parser.jsonl,
                                                          results/parser_routes.json
"""
import collections
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(EXP / "mgsm_steering"))

from analyse import correct, judge, letters, lid, words  # noqa: E402  (../mgsm_steering/analyse.py; loads fastText)

SEED = 0
HARD = ("sw", "te", "bn", "th")
N_LANG = collections.defaultdict(lambda: 20, {L: 50 for L in HARD})
N_PARSER = {"boxed": 10, "cue": 30, "text": 10, "last": 10, "multi": 10, "none": 30}
MODELS = ("llama-3.1-8b", "qwen3-8b", "qwen3-32b", "gemma3-12b")
OUT = HERE / "results"


def held_out(model):
    return json.loads((EXP / "mgsm_crosslingual/results" / model / "main_tests.json").read_text())["held_out_pairs"]


def mgsm_files(model):
    """{method: [(pair, path)]} of the held-out pairs."""
    gen = EXP / "mgsm_crosslingual/results" / model / "generations"
    best = json.loads((gen / "chosen_instruction.json").read_text())["arm"]
    paths = {"instruction": lambda k: gen / "test" / f"instruction_{k}.jsonl",
             "best_prompt": lambda k: gen / "test" / f"{best}_{k}.jsonl",
             "recover": lambda k: gen / "recover" / "test" / f"recover_{k}.jsonl",
             "lape": lambda k: gen / "lape" / "test" / f"lape_{k}.jsonl",
             "pols": lambda k: gen / "test" / f"instruction_steer_prompt_{k}.jsonl"}
    return {m: [(k, f(k)) for k in held_out(model)] for m, f in paths.items()}


def strict(response, lang):
    """in T, and no line of >= 5 words labelled as a language other than T with p > 0.5."""
    if not judge(response, lang)[0]:
        return False
    from analyse import ANSWER_LINE
    lines = [" ".join(letters(l).split()) for l in ANSWER_LINE.sub("", response).split("\n")]
    return not any(len(words(lang)(l)) >= 5 and (x := lid(l))[0] != lang and x[1] > 0.5 for l in lines if l)


def sample_lang(rng):
    pool = collections.defaultdict(list)  # T -> [(model, method, pair, line number)]
    for model in MODELS:
        for method, files in mgsm_files(model).items():
            for k, path in files:
                n = sum(1 for _ in open(path))
                pool[k.split("-")[1]] += [(model, method, k, path, i) for i in range(n)]
    rows = []
    for T in sorted(pool):
        for model, method, k, path, i in sorted(rng.sample(pool[T], N_LANG[T]), key=lambda x: (x[0], x[1], x[2], x[4])):
            r = json.loads(open(path).readlines()[i])
            assert r["lang"] == T
            rows.append(dict(model=model, method=method, pair=k, src=k.split("-")[0], tgt=T, id=r["id"],
                             response=r["response"], correct=correct(r), in_t=judge(r["response"], T)[0],
                             strict_in_t=strict(r["response"], T), pool=len(pool[T])))
    return rows


def sample_parser(rng):
    sys.path.insert(0, str(EXP / "mmlu_prox"))
    import os
    os.environ["XL_MODEL"] = "llama-3.1-8b"
    import pilot
    opts = {r["id"]: r for r in pilot.sample()}
    gen = EXP / "mmlu_prox/results/llama-3.1-8b/generations/pilot_4096_from2048"
    arms = {"instruction": "instruction", "best_prompt": "instruction_target", "recover": "recover", "lape": "lape",
            "pols": "instruction_steer_prompt"}
    pool = collections.defaultdict(list)
    for method, arm in arms.items():
        for k in held_out("llama-3.1-8b"):
            for r in map(json.loads, open(gen / f"{arm}_{k}.jsonl")):
                options = opts[r["id"]]["text"][r["src"]][1]
                letter, how = pilot.letter(r["response"], options)
                pool[how or "none"].append(dict(model="llama-3.1-8b", method=method, pair=k, src=r["src"],
                                                tgt=r["tgt"], id=r["id"], subset=r["subset"], gold=r["answer"],
                                                input=r["input"], response=r["response"], parsed=letter,
                                                route=how or "none"))
    rows = []
    for route in N_PARSER:
        for r in sorted(rng.sample(pool[route], min(N_PARSER[route], len(pool[route]))),
                        key=lambda x: (x["method"], x["pair"], x["id"])):
            rows.append(r | {"pool": len(pool[route])})
    return rows, {route: len(v) for route, v in pool.items()}


def write(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main():
    OUT.mkdir(exist_ok=True)
    lang = sample_lang(random.Random(SEED))
    write(OUT / "sample_lang.jsonl", lang)
    print(len(lang), "language items;", collections.Counter((r["tgt"], r["in_t"]) for r in lang))
    parser, routes = sample_parser(random.Random(SEED))
    write(OUT / "sample_parser.jsonl", parser)
    (OUT / "parser_routes.json").write_text(json.dumps(routes, indent=1) + "\n")
    print(len(parser), "parser items; routes in the pool:", routes)


if __name__ == "__main__":
    main()
