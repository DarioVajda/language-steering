"""Generation speed of the steering methods: the instruction alone (no steering), prompt-only steering at one layer
(instruction_steer_prompt, POLS), the same at every token (instruction_steer), and ReCoVeR (all blocks, every
token, restore_norm) and LAPE (every MLP's activation at every token), each at its dev-chosen setting
(langsteer.mgsm.steering, langsteer.mgsm.baselines), through the same code as the experiments (Model.generate).

Every row generates exactly N_NEW tokens (EOS is disabled), so all arms do the same work but for the steering.
Prefill time is the time of a call with 1 new token; decode time per step is (t(N_NEW) - t(1)) / (N_NEW - 1).
Prompts: the instruction prompts of the first test items of PAIR, at several batch sizes; each timing is the
median of REPS runs after a warm-up run, with CUDA synchronised.

Run every model on the same GPU, one after the other, so that the timings are comparable across models.

Usage: python -m langsteer.run --models llama-3.1-8b qwen3-8b gemma3-12b qwen3-32b mgsm.speed [out]
       ->  results/<model>/<out> (default speed.json)
"""
import json
import statistics
import sys
import time

import torch

from lape.hooks import Lape, Neurons
from langsteer.mgsm import prompt, split
from langsteer.mgsm.steering import GEN, MODEL, RES
from langsteer.model import Model
from pols.hooks import Steer
from recover.hooks import Recover
from recover.vectors import vector

N_NEW, REPS, BATCHES, PAIR = 512, 3, (1, 16, 128), ("de", "ja")


def timed(M, n_new, texts, steer):
    ts = []
    for _ in range(REPS + 1):
        torch.cuda.synchronize()
        t = time.perf_counter()
        res = M.generate(texts, steer() if steer else None, max_new=n_new)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
        assert all(k == n_new for _, k, _ in res), "every row must generate exactly n_new tokens"
    return statistics.median(ts[1:])


def main():
    M = Model(MODEL)
    M.eos = torch.tensor([-1], device="cuda")  # no row stops early
    s, t = PAIR
    pols = json.loads((GEN / "chosen.json").read_text())
    rec = json.loads((GEN / "recover" / "chosen.json").read_text())
    lape = Lape.chosen(MODEL, json.loads((GEN / "lape" / "chosen.json").read_text()))
    mu, mu_rec = torch.load(GEN / "vectors.pt"), torch.load(GEN / "recover" / "vectors.pt")
    test = split()["test"]
    out = dict(model=MODEL, gpu=torch.cuda.get_device_name(), n_new=N_NEW, reps=REPS, pair=f"{s}-{t}", results=[])
    for bs in BATCHES:
        texts = [prompt("instruction", r, s, t) for r in test[:bs]]

        def steer(arm, po):
            l, a = pols[arm]["layer"], pols[arm]["alpha"]
            return lambda: Steer(l, [a * (mu[t][l] - mu[s][l])] * bs, prompt_only=po)

        arms = {  # each call builds its intervention, as the experiments do (LAPE's tables, ReCoVeR's unit vectors)
            "instruction": None,
            "pols": steer("instruction_steer_prompt", True),
            "single_layer_all_tokens": steer("instruction_steer", False),
            "recover": lambda: Recover([vector(mu_rec, s, t)] * bs, rec["alpha"], rec["restore_norm"]),
            "lape": lambda: Neurons(lape, [(s, t)] * bs),
        }
        for arm, kw in arms.items():
            t1, tn = timed(M, 1, texts, kw), timed(M, N_NEW, texts, kw)
            step = (tn - t1) / (N_NEW - 1)
            r = dict(arm=arm, batch=bs, prefill_s=t1, total_s=tn, decode_ms_per_step=1000 * step,
                     decode_tokens_per_s=bs / step)
            out["results"].append(r)
            print(json.dumps(r), flush=True)
    (RES / (sys.argv[1] if len(sys.argv) > 1 else "speed.json")).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
