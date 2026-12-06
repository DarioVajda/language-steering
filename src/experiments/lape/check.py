"""Checks neurons.py and Model.generate(lape=...) against CLaS-Bench's own code (github.com/d-gurgurov/CLaS-Bench @
72ca457), run on the Hugging Face model: their MLP forwards (identification/lape_activation.py and 3-lape_generate.py:
factory_llama, factory_gemma2, which they patch into vLLM's MLPs) are executed as is on a shim of each Hugging Face MLP
(gate_up_proj = the concatenation of gate_proj and up_proj, as vLLM's fused projection).
  record     record() == their recording forward: over_zero, activation sums and counts, and the logits
  corpus     every language's corpus has N_TOKENS tokens
  mlp        each MLP's output with our hook == with their intervention forward (torch.equal), for every method x
             deactivation, pairs sharing neurons, layers without neurons, and a batch mixing several pairs
  generate   generate(lape=...) on a batch mixing pairs == the same batch generated with their forward patched in for
             each pair in turn (the token ids of that pair's rows; all rows run MAX_NEW tokens, so the batch is the
             same throughout)
  smoke      a tiny recording of every language, identify(), and a few generations, printed
(identify() == lape_identify.py on their shipped Llama recordings: checked on the login node, see README.md.)

Usage: python src/experiments/lape/check.py <model> <CLaS-Bench clone>
"""
import ast
import random
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "mgsm_steering"))
import generate as G  # noqa: E402
import neurons as N  # noqa: E402

PROMPTS = ["Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her "
           "friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. "
           "How much in dollars does she make every day at the farmers' market?",
           "Write a short story about a lighthouse keeper who finds a message in a bottle.",
           "Explain why the sky is blue.",
           "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?",
           "Describe your favourite city in a few sentences.",
           "What are the three most important things to know about photosynthesis?"]


def their(path, file, names, **glob):
    """The functions names of CLaS-Bench's file, executed as written with the globals glob."""
    tree = ast.parse((Path(path) / file).read_text())
    ns = dict(torch=torch, F=F, **glob)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module([node], []), file, "exec"), ns)
    return [ns[n] for n in names]


class Shim:
    """vLLM's view of a Hugging Face MLP: gate_up_proj and down_proj return (output, bias)."""

    def __init__(self, mlp):
        self.gate_up_proj = lambda x: (torch.cat([mlp.gate_proj(x), mlp.up_proj(x)], -1), None)
        self.down_proj = lambda x: (mlp.down_proj(x), None)


def patch(M, forwards):
    """Replace every MLP's forward by forwards[l] (a function of (self, x)) on its shim; returns an undo."""
    old = []
    for l, b in enumerate(M.blocks):
        shim = Shim(b.mlp)
        old.append(b.mlp.forward)
        b.mlp.forward = types.MethodType(lambda self, x, f=forwards[l], s=shim: f(s, x), b.mlp)

    def undo():
        for b, f in zip(M.blocks, old):
            b.mlp.forward = f
    return undo


def gemma(model):
    return model.startswith("gemma")


def their_recorder(M, model, clas):
    """Their recording forwards of every layer, and their (over_zero, activation_sums, activation_counts)."""
    c = M.model.config.get_text_config()
    L, I = c.num_hidden_layers, c.intermediate_size
    t = (torch.zeros(L, I, dtype=torch.int32, device="cuda"), torch.zeros(L, I, dtype=torch.float32, device="cuda"),
         torch.zeros(L, I, dtype=torch.int32, device="cuda"))
    fl, fg = their(clas, "identification/lape_activation.py", ["factory_llama", "factory_gemma2"],
                   over_zero=t[0], activation_sums=t[1], activation_counts=t[2])
    return [(fg if gemma(model) else fl)(l) for l in range(L)], t


def check_record(M, model, clas, ids):
    n = ids.size(0) // N.CHUNK * N.CHUNK
    x = ids[:n].reshape(-1, N.CHUNK)
    with torch.inference_mode():
        ours = N.record(M, ids, bs=2)
        ref_logits = M.model(input_ids=x[:2].cuda()).logits
        forwards, (oz, sums, counts) = their_recorder(M, model, clas)
        undo = patch(M, forwards)
        try:
            for i in range(0, x.size(0), 2):
                M.decoder(input_ids=x[i:i + 2].cuda(), use_cache=False)
            avg = sums / counts.float()  # before the logits pass below, which their forward also counts
            oz, counts = oz.clone(), counts.clone()
            their_logits = M.model(input_ids=x[:2].cuda()).logits
        finally:
            undo()
    ok = dict(over_zero=torch.equal(ours["over_zero"], oz.cpu()),
              counts=torch.equal(ours["activation_counts"], counts.cpu()),
              average=torch.equal(ours["average_activations"], avg.cpu()),
              n=ours["n"] == n == int(counts[0, 0]),
              logits=torch.equal(ref_logits, their_logits))
    print(f"  record: {ok}  (n {n}, mean P(act > 0) {(ours['over_zero'].double() / n).mean():.4f})", flush=True)
    return all(ok.values())


def fake_tables(L, I, seed=0):
    """Masks with shared neurons between languages and some empty layers, and positive averages."""
    g = torch.Generator().manual_seed(seed)
    base = [torch.randperm(I, generator=g)[: I // 50] for _ in range(L)]
    masks = []
    for k in range(len(N.LANGS)):
        lm = []
        for l in range(L):
            if (k + l) % 7 == 0:
                lm.append(torch.tensor([], dtype=torch.long))
                continue
            own = torch.randperm(I, generator=g)[: I // 200]
            shared = base[l][k % 3:: 3][:20]  # languages k and k + 3 share neurons
            lm.append(torch.unique(torch.cat([own, shared])).sort().values)
        masks.append(lm)
    avg = torch.rand(L, I, len(N.LANGS), generator=g) * 0.3 + 0.01
    return masks, avg


def their_forward(clas, model, masks, avg, method, deact, s, t):
    """Their apply_intervention for deactivate s (if deact) and activate t: the forward of every layer."""
    fl, fg = their(clas, "3-lape_generate.py", ["factory_llama", "factory_gemma2"])
    factory = fg if gemma(model) else fl
    si, ti = N.LANGS.index(s), N.LANGS.index(t)
    out = []
    for l in range(len(masks[ti])):
        d = masks[si][l].to("cuda") if deact else None
        a = masks[ti][l].to("cuda")
        boost = avg[l, masks[ti][l], ti].to("cuda") if len(masks[ti][l]) > 0 else torch.tensor([]).to("cuda")
        out.append(factory(l, d, a, boost, method, 0.0, 1.0))
    return out


def check_mlp(M, model, clas):
    c = M.model.config.get_text_config()
    L, I, D = c.num_hidden_layers, c.intermediate_size, c.hidden_size
    masks, avg = fake_tables(L, I)
    pairs = [("en", "ja"), ("ja", "en"), ("de", "fr"), ("bn", "te")]  # de and fr, en and fr, ... share neurons
    g = torch.Generator(device="cuda").manual_seed(1)
    ok = True
    with torch.inference_mode():
        for method in ("additive", "replacement"):
            for deact in (False, True):
                lape = N.Lape(masks, avg, method, deact)
                keep, add = lape(pairs)
                for l in sorted({0, 1, L // 3, L // 2, L - 1}):
                    mlp = M.blocks[l].mlp
                    # a realistic input: scaled like a post-norm hidden state; rows of different pairs
                    x = (torch.randn(len(pairs), 7, D, generator=g, device="cuda") * 2).to(torch.bfloat16)

                    def ours(rows):
                        st = {"vec": torch.tensor(rows, device="cuda")}
                        hs = M.lape_hooks(st, keep, add)
                        try:
                            return mlp(x[rows])
                        finally:
                            for h in hs:
                                h.remove()
                    batch = ours(list(range(len(pairs))))  # rows of different pairs in one batch
                    for k, (s, t) in enumerate(pairs):
                        f = their_forward(clas, model, masks, avg, method, deact, s, t)[l]
                        ref = f(Shim(mlp), x[k:k + 1])
                        same = torch.equal(ours([k]), ref)  # the same shapes: must be bit-identical
                        # in the mixed batch, row k: theirs for (s, t) on the whole batch (the same shapes), row k
                        in_batch = torch.equal(batch[k:k + 1], f(Shim(mlp), x)[k:k + 1])
                        si, ti = N.LANGS.index(s), N.LANGS.index(t)
                        expect = len(masks[ti][l]) > 0 or (deact and len(masks[si][l]) > 0)
                        changed = not torch.equal(ref, mlp(x[k:k + 1]))
                        if not same or not in_batch or changed != expect:
                            print(f"  mlp FAIL {method} deact={deact} layer {l} pair {s}->{t}: equal {same}, "
                                  f"equal in the mixed batch {in_batch}, "
                                  f"changes the output {changed} (expected {expect})", flush=True)
                            ok = False
    print(f"  mlp: {'ok' if ok else 'FAIL'}", flush=True)
    return ok


def check_generate(M, model, clas, max_new):
    c = M.model.config.get_text_config()
    masks, avg = fake_tables(c.num_hidden_layers, c.intermediate_size, seed=2)
    pairs = [("en", "ja"), ("en", "de"), ("ja", "en")]
    texts = [p for p in PROMPTS[:4] for _ in pairs]
    vecs = [pr for _ in PROMPTS[:4] for pr in pairs]
    old = G.MAX_NEW
    G.MAX_NEW = max_new
    ok, agree = True, []
    try:
        for method in ("additive", "replacement"):
            for deact in (False, True):
                lape = N.Lape(masks, avg, method, deact)
                ours = M.generate(texts, vecs=vecs, lape=lape, return_ids=True)
                for pr in pairs:
                    undo = patch(M, their_forward(clas, model, masks, avg, method, deact, *pr))
                    try:
                        ref = M.generate(texts, return_ids=True)
                    finally:
                        undo()
                    for i in range(len(texts)):
                        if vecs[i] != pr:
                            continue
                        same = ours[i][-1] == ref[i][-1]
                        full = ours[i][1] == max_new and ref[i][1] == max_new
                        agree.append(same)
                        if full and not same:
                            ok = False
                            print(f"  generate FAIL {method} deact={deact} {pr} prompt {i}", flush=True)
                        if not full:
                            print(f"  (a row finished early at max_new {max_new}: {method} deact={deact} {pr} prompt "
                                  f"{i}, equal {same})", flush=True)
    finally:
        G.MAX_NEW = old
    print(f"  generate (max_new {max_new}): {'ok' if ok else 'FAIL'}; identical rows {sum(agree)}/{len(agree)}",
          flush=True)
    return ok


def smoke(M, model):
    c = M.model.config.get_text_config()
    stats = []
    for L in N.LANGS:
        texts = N.wiki_texts(L)
        ids = []
        order = list(range(len(texts)))
        random.Random(N.SEED).shuffle(order)
        for i in order:
            if texts[i] and texts[i].strip():
                ids.extend(M.tok.encode(texts[i], add_special_tokens=False))
            if len(ids) >= 8 * N.CHUNK:
                break
        stats.append(N.record(M, torch.tensor(ids[:8 * N.CHUNK]), bs=4))
    oz = torch.stack([d["over_zero"] for d in stats], -1)
    n = torch.tensor([d["n"] for d in stats])
    avg = torch.stack([d["average_activations"] for d in stats], -1)
    masks = N.identify(oz, n, 0.01)
    print("  smoke: neurons per language at 1% (32k tokens each): "
          + " ".join(f"{L} {sum(len(x) for x in masks[i])}" for i, L in enumerate(N.LANGS)), flush=True)
    old = G.MAX_NEW
    G.MAX_NEW = 64
    try:
        for cfg in N.CONFIGS[:4]:
            lape = N.Lape(masks, avg, cfg[0], cfg[1])
            out = M.generate([PROMPTS[0] + "\n\nAnswer in Japanese."] * 2 + [PROMPTS[2]],
                             vecs=[("en", "ja"), ("en", "de"), ("en", "fr")], lape=lape)
            for (s, t), o in zip([("en", "ja"), ("en", "de"), ("en", "fr")], out):
                print(f"    {N.config_name(cfg)} {s}->{t}: {o[0][:150]!r}", flush=True)
        print(f"    none: {M.generate([PROMPTS[2]])[0][0][:150]!r}", flush=True)
    finally:
        G.MAX_NEW = old


def check_corpus(M):
    ok = True
    for L in N.LANGS:
        try:
            ids = N.corpus(L, M.tok)
            print(f"  corpus {L}: {ids.numel()} tokens", flush=True)
        except AssertionError as e:
            print(f"  corpus FAIL {e}", flush=True)
            ok = False
    return ok


def main():
    model, clas = sys.argv[1], sys.argv[2]
    torch.manual_seed(0)
    M = G.Model(G.MODELS[model]["hf"])
    # each block has its own act_fn module, as the hooks assume
    assert len({id(b.mlp.act_fn) for b in M.blocks}) == len(M.blocks)
    act = type(M.blocks[0].mlp.act_fn).__name__
    print(f"{model}: act_fn {act}", flush=True)
    assert act == ("GELUTanh" if gemma(model) else "SiLUActivation") or act in ("PytorchGELUTanh", "SiLU"), act
    texts = N.wiki_texts("en")
    ids = torch.tensor([t for x in texts[:200] for t in M.tok.encode(x, add_special_tokens=False)][:6 * N.CHUNK + 100])
    res = dict(record=check_record(M, model, clas, ids), mlp=check_mlp(M, model, clas),
               generate=check_generate(M, model, clas, 48))
    check_generate(M, model, clas, 400)  # rows finish at different times: reported, not required
    smoke(M, model)
    res["corpus"] = check_corpus(M)
    print(f"{model}: {'ALL OK' if all(res.values()) else 'FAILED'} {res}", flush=True)


if __name__ == "__main__":
    main()
