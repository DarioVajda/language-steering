"""Compare the judge's labels (judge.py) with our metrics on the audit samples (sample.py).

lang    our in_t against the judge's reading of the same definition (main language T and, for T other than English,
        no full sentence or line in English), and strict_in_t against "entirely T" (main language T and no other
        language). Per target language: agreement, false accepts (ours in T, the judge not) and false rejects (the
        reverse), and the judge's categories; overall: weighted by the pool of each language (the four hard
        languages are oversampled), with Cohen's kappa of the weighted table; the change of the in-T and success
        rates if the judge's label replaced ours (success = correct and in T).
parser  the parser's letter (none and multi as such) against the judge's; per route and weighted by the routes'
        pool sizes: agreement, and the change of accuracy if the judge's letter replaced the parser's.
95% intervals: a bootstrap within each stratum (language or route), N_BOOT resamples.
Responses the judge gave no parsable label are reported and left out.

Usage: python -m langsteer.validation.analyse   ->  experiments/results/validation/summary.json
"""
import collections
import json
import random

from langsteer.paths import RESULTS

RES = RESULTS / "validation"
N_BOOT, SEED = 2000, 0


def load(name):
    key = lambda r: (r["model"], r["method"], r["pair"], r["id"])
    lab = {key(r): r["label"] for r in map(json.loads, open(RES / f"judge_{name}.jsonl"))}
    rows = [r | {"label": lab.get(key(r))} for r in map(json.loads, open(RES / f"sample_{name}.jsonl"))]
    return rows


def code(x):
    return str(x).strip().lower().replace("_", "-").split("-")[0]


def lang_labels(r):
    """(judge in T by our definition, judge entirely T, category) or None."""
    lab = r["label"]
    if not isinstance(lab, dict) or "main" not in lab:
        return None
    main, others = code(lab["main"]), {code(o) for o in lab.get("others") or []} - {code(lab["main"])}
    T, S = r["tgt"], r["src"]
    metric = main == T and (T == "en" or "en" not in others)
    entirely = main == T and not others
    cat = ("T" if entirely else "T + " + ",".join(sorted(others))) if main == T else \
          ("S" if main == S else "en" if main == "en" else "other")
    return metric, entirely, cat


def weighted(strata, stat, weight):
    """sum_k w_k stat(rows_k) / sum_k w_k over the strata (k -> rows)."""
    tot = sum(weight[k] for k in strata)
    return sum(weight[k] * stat(rs) for k, rs in strata.items()) / tot


def boot(strata, stat, weight, rng):
    vals = sorted(weighted({k: [rs[rng.randrange(len(rs))] for _ in rs] for k, rs in strata.items()}, stat, weight)
                  for _ in range(N_BOOT))
    return [vals[int(0.025 * N_BOOT)], vals[int(0.975 * N_BOOT) - 1]]


def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def kappa(pairs, w):
    """Cohen's kappa of (ours, judge) booleans with weights w."""
    t = sum(w)
    po = sum(wi for (a, b), wi in zip(pairs, w) if a == b) / t
    pa, pb = sum(wi for (a, _), wi in zip(pairs, w) if a) / t, sum(wi for (_, b), wi in zip(pairs, w) if b) / t
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def analyse_lang(rng):
    rows = load("lang")
    bad = [r for r in rows if lang_labels(r) is None]
    rows = [r | dict(zip(("j_metric", "j_entirely", "j_cat"), lang_labels(r))) for r in rows if lang_labels(r)]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["tgt"]].append(r)
    pool = {T: rs[0]["pool"] for T, rs in by.items()}
    out = {"n": len(rows), "unlabelled": len(bad), "per_language": {}, "overall": {}}
    for T, rs in sorted(by.items()):
        out["per_language"][T] = dict(
            n=len(rs), ours_in_t=sum(r["in_t"] for r in rs), judge_in_t=sum(r["j_metric"] for r in rs),
            agree=mean([r["in_t"] == r["j_metric"] for r in rs]),
            false_accept=sum(r["in_t"] and not r["j_metric"] for r in rs),
            false_reject=sum(r["j_metric"] and not r["in_t"] for r in rs),
            agree_strict=mean([r["strict_in_t"] == r["j_entirely"] for r in rs]),
            judge_categories=dict(collections.Counter(r["j_cat"] for r in rs)))
    for name, ours, judge in (("metric", "in_t", "j_metric"), ("strict", "strict_in_t", "j_entirely")):
        stats = {"agree": lambda rs: mean([r[ours] == r[judge] for r in rs]),
                 "false_accept": lambda rs: mean([r[ours] and not r[judge] for r in rs]),
                 "false_reject": lambda rs: mean([r[judge] and not r[ours] for r in rs]),
                 "in_t_change": lambda rs: mean([r[judge] - r[ours] for r in rs]),
                 "success_change": lambda rs: mean([r["correct"] * (r[judge] - r[ours]) for r in rs])}
        w = [pool[r["tgt"]] / len(by[r["tgt"]]) for r in rows]
        out["overall"][name] = {k: [weighted(by, f, pool), *boot(by, f, pool, rng)] for k, f in stats.items()} | \
                               {"kappa": kappa([(r[ours], r[judge]) for r in rows], w)}
    out["unlabelled_items"] = [dict(model=r["model"], method=r["method"], pair=r["pair"], id=r["id"]) for r in bad]
    return out


def analyse_parser(rng):
    rows = load("parser")
    norm = lambda x: {"multi": "multiple", None: "none"}.get(x, x)
    bad = [r for r in rows if not isinstance(r["label"], dict) or "letter" not in r["label"]]
    rows = [r | {"j": str(r["label"]["letter"]).strip().strip("()").upper().replace("NONE", "none")
                 .replace("MULTIPLE", "multiple"), "p": "multiple" if r["route"] == "multi" else norm(r["parsed"])} for r in rows if r not in bad]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["route"]].append(r)
    pool = json.loads((RES / "parser_routes.json").read_text())
    stats = {"agree": lambda rs: mean([r["p"] == r["j"] for r in rs]),
             "accuracy_change": lambda rs: mean([(r["j"] == r["gold"]) - (r["p"] == r["gold"]) for r in rs])}
    out = {"n": len(rows), "unlabelled": len(bad), "route_pool": pool, "per_route": {}, "overall": {}}
    for route, rs in by.items():
        out["per_route"][route] = dict(n=len(rs), agree=stats["agree"](rs), accuracy_change=stats["accuracy_change"](rs),
                                       disagreements=[dict(parsed=r["p"], judge=r["j"], gold=r["gold"], method=r["method"],
                                                           pair=r["pair"], id=r["id"]) for r in rs if r["p"] != r["j"]])
    out["overall"] = {k: [weighted(by, f, pool), *boot(by, f, pool, rng)] for k, f in stats.items()}
    return out


def main():
    rng = random.Random(SEED)
    out = {"n_boot": N_BOOT, "seed": SEED, "lang": analyse_lang(rng), "parser": analyse_parser(rng)}
    (RES / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    lang, parser = out["lang"], out["parser"]
    print(f"language: {lang['n']} items ({lang['unlabelled']} unlabelled)")
    for T, s in lang["per_language"].items():
        print(f"  {T}: n {s['n']}, agree {s['agree']:.2f}, false accept {s['false_accept']}, false reject "
              f"{s['false_reject']}, strict agree {s['agree_strict']:.2f}  {s['judge_categories']}")
    for name, s in lang["overall"].items():
        print(f"  {name}: kappa {s['kappa']:.2f}; " + "; ".join(f"{k} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
                                                             for k, v in s.items() if k != "kappa"))
    print(f"parser: {parser['n']} items ({parser['unlabelled']} unlabelled)")
    for route, s in parser["per_route"].items():
        print(f"  {route}: n {s['n']}, agree {s['agree']:.2f}, accuracy change {s['accuracy_change']:+.2f}; "
              f"{[(d['parsed'], d['judge'], d['gold']) for d in s['disagreements']]}")
    print("  overall: " + "; ".join(f"{k} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for k, v in parser["overall"].items()))


if __name__ == "__main__":
    main()
