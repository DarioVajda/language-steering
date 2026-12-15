"""Check of the several-layer path of the steering hook (pols.hooks.Steer with a tuple of layers), which the
every-layer arms of the ablation use (langsteer.mgsm.baselines --method every_steer*): with one layer given as a
tuple, (l,), the generated tokens must be identical to the single-layer path (layer=l) that produced the runs of
POLS and instruction_steer, all-token and prompt-only. Also prints one every-layer response per alpha as a sanity
check. A few MGSM dev prompts, 128 new tokens; the ReCoVeR vectors of langsteer.mgsm.baselines (all layers).

Usage: python -m langsteer.run --models <model> pols.check
"""
import sys

import torch

from langsteer.mgsm import prompt, split
from langsteer.mgsm.steering import GEN, LAYERS, MODEL
from langsteer.model import Model
from pols.hooks import Steer


def main():
    M = Model(MODEL)
    mu = torch.load(GEN / "recover" / "vectors.pt")
    pairs = [("de", "ja"), ("zh", "ru"), ("sw", "fr"), ("ja", "de")]
    items = [(r, s, t) for s, t in pairs for r in split()["dev"][:4]]
    texts = [prompt("instruction", r, s, t) for r, s, t in items]
    l = LAYERS[2]
    ok = True
    for po in (False, True):
        v = [1.0 * (mu[t][l] - mu[s][l]) for _, s, t in items]
        a = M.generate(texts, Steer(l, v, po), return_ids=True, max_new=128)
        b = M.generate(texts, Steer((l,), [x[None] for x in v], po), return_ids=True, max_new=128)
        same = sum(x[-1] == y[-1] for x, y in zip(a, b))
        ok &= same == len(a)
        print(f"layer {l}, prompt_only={po}: identical token ids {same}/{len(a)}", flush=True)
    n = len(M.blocks)
    for alpha in (0.02, 0.1, 0.5):
        vecs = [alpha * (mu[t] - mu[s])[1:n] for _, s, t in items[:2]]
        out = M.generate(texts[:2], Steer(tuple(range(1, n)), vecs), max_new=128)
        print(f"every layer, prompt-only, alpha {alpha}: {out[0][0][:100]!r}", flush=True)
    print("CHECK", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
