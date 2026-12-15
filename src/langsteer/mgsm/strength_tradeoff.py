"""The data of the paper's strength trade-off figure: success, in-T rate and accuracy on dev (mean over the 11 tuning
pairs) over ReCoVeR's alpha grid (with norm restore) and over POLS's alpha grid at its chosen layer, for every model
(CPU, minutes; after mgsm.steering and mgsm.baselines --method recover).

Usage: python -m langsteer.mgsm.strength_tradeoff   ->  experiments/results/mgsm/strength_tradeoff.json
"""
import json
import re
from collections import defaultdict

from langsteer.judge import load, score
from langsteer.paths import RESULTS
from pols import SETTINGS

R = RESULTS / "mgsm"


def macro(path):
    rows = load(path)
    by = defaultdict(list)
    for r in rows:
        by[(r["src"], r["tgt"])].append(r)
    s = [score(v) for v in by.values()]
    m = {k: sum(x[k] for x in s) / len(s) for k in ("success", "accuracy", "in_lang")}
    m["pairs"] = len(s)
    m["capped"] = sum(r.get("capped", False) or False for r in rows) / len(rows)
    return m


def alpha(f, pattern):
    return float(re.search(pattern, f.name).group(1))


def main():
    out = {}
    for model, (L, _) in SETTINGS.items():
        g = R / model / "generations"
        res = {"instruction": macro(g / "dev" / "instruction.jsonl")}
        for f in sorted((g / "recover" / "dev").glob("recover_a*_r1.jsonl"), key=lambda f: alpha(f, r"_a([\d.]+)_")):
            res["recover a=" + re.search(r"_a([\d.]+)_", f.name).group(1)] = macro(f)
        for f in sorted((g / "dev").glob(f"instruction_steer_prompt_L{L}_a*.jsonl"),
                        key=lambda f: alpha(f, r"_a([\d.]+)\.jsonl")):
            res[f"pols L{L} a=" + re.search(r"_a([\d.]+)\.jsonl", f.name).group(1)] = macro(f)
        out[model] = res
        print(f"\n== {model}")
        for k, m in res.items():
            print(f"{k:22s} succ {m['success']:.3f}  inT {m['in_lang']:.3f}  acc {m['accuracy']:.3f}  pairs {m['pairs']}")
    (R / "strength_tradeoff.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
