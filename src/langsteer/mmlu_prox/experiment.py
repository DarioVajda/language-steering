"""Cross-lingual MMLU-ProX (langsteer.mmlu_prox): does the instruction fail to set the answer language outside maths,
and do POLS and the baselines, at their settings chosen on MGSM, carry over?

Arms (the user message: the question, its options and COT[S], see langsteer.mmlu_prox.prompt):
  cot          the prompt alone (the answer is wanted in S)
  instruction  the same + " " + INSTRUCTION[S][T] ("Answer in <T>." written in S, as on MGSM)
  instruction_steer_prompt   POLS: the instruction prompt, + alpha * v_(S->T)(l) on the prompt only, with the FLORES
               vectors and the (layer, alpha) chosen on MGSM dev (langsteer.mgsm.steering: generations/vectors.pt,
               chosen.json), reused without tuning on MMLU-ProX
  instruction_en  the cot prompt + " " + "Answer in <T>." in English (ENGLISH[T])
  instruction_system  the cot prompt, with INSTRUCTION[S][T] as a system message, as on MGSM (Gemma-3's chat template
               has no system role and puts it at the start of the user turn); run only for Gemma-3-12B, the model
               whose prompt variant chosen on MGSM dev it is (--arms)
  recover      ReCoVeR as in langsteer.mgsm.baselines: the instruction prompt, alpha * (r_T - r_S)(j) / |.| added at
               every block and token, with the norm restore, at the alpha chosen on MGSM dev (generations/recover/),
               reused without tuning, like POLS
  instruction_target  the cot prompt + " " + "Answer in <T>." written in T (TARGET[T], as on MGSM); the prompt
               variant chosen on MGSM dev for Llama-3.1-8B and both Qwen3 models, reused without tuning
  instruction_prefill the instruction prompt, with the answer started by COT[T] (forced, as a prefix; the model
               continues it), as on MGSM; its language is judged on the continuation only (the forced start removed),
               its letter on the whole answer
  instruction_steer_prompt_prefill  POLS at its setting, with the forced start of instruction_prefill (not steered:
               part of the answer), scored like it
  lape         LAPE as in langsteer.mgsm.baselines: the instruction prompt, S's neurons deactivated and/or T's set to
               or increased by their mean activation, in every MLP at every token, at the configuration chosen on
               MGSM dev (generations/lape/), reused without tuning, like POLS
  recover_prefill, lape_prefill  recover and lape at their settings, with the forced start of instruction_prefill,
               scored like it (as langsteer.mgsm.baselines_prefill); both steer every position as published, so the
               forced start is steered too
The last six are run only when asked for (--arms); instruction_target and instruction_prefill are prompt
baselines without settings. COT[S] is "Let's think step by step." in S, as MMLU-ProX writes it in its own worked
examples (validation split).
Pairs: the 11 tuning pairs of MGSM (TUNE), or with --pairs all all 110 ordered pairs (the same unit files; the analysis
adds the tuning and the 99 held-out pairs) -> results[...]_all.json. Greedy decoding (langsteer.model), at most
--max-new new tokens: 2048 on MGSM, but Bengali and Telugu answers that finish are about 2.5 times as long in
Llama-3.1 tokens as those of the other languages (median about 1150 against 450), so 2048 cuts many of them;
4096 gives them the room 2048 gives the others.

Options (the runs of the paper: --pairs all --max-new 4096 --first-cap 2048, and --format boxed for every model but
Llama-3.1-8B, whose answers are parsed free-form):
  --format boxed adds FORMAT[S] ("Finish your answer with \\boxed{X}, where X is the letter of the correct option.",
    in S) after COT[S] in every arm, and the letter is the last \\boxed{X} (none: wrong; a letter in T's script, with
    no Latin box, is read through TRANSLIT); outputs get the suffix _boxed.
  --first-cap C generates in two stages instead of one pass: stage 1 generates at most C new tokens, stage 2
    continues every response capped there from its own C tokens (forced, as a prefix: greedy decoding is the same
    continuation, up to the rounding of recomputing those tokens in one pass) to --max-new in all, the capped
    responses of all units pooled into full batches. A batch decodes until its last response stops, and most capped
    responses are repetition loops that run to the cap, so in one pass a single loop keeps a nearly empty batch
    decoding to --max-new; pooled, they share full batches. Stage 1 -> generations/pilot_<max new>_from<C>/stage1/,
    stage 2 -> stage2/<arm>_<chunk>, merged into the units by the analysis.
  --first N keeps only the first N questions of each category, as a small test: its outputs go to
    generations/pilot[...]_first<N>/ and pilot[...]_first<N>.json, and units already generated on the whole sample
    (pilot[...]/) are read from there, restricted to those questions.
  --pool generates all units of an arm in one call (for small samples, e.g. with --first).

Stages (`work`; claims under the generations folder's claims/):
  generate  the units (cot in one S, or one arm on one pair; 400 questions each), stage 1 when staged
            -> results/<model>/generations/pilot[...]/<unit>.jsonl
  continue  (staged) the capped stage-1 responses of each arm, in chunks of CHUNK
  analyse   merge the stages, then the letter, accuracy, in-language rate, success, per subset, arm and pair
            -> results/<model>/pilot[...].json, and the per-question scores for langsteer.mmlu_prox.tests ->
            pilot[...]_items.json (not in the repository)

Usage: python -m langsteer.run --models <model> --gpus <n> mmlu_prox.experiment work [options]
       python -m langsteer.run --models <model> mmlu_prox.experiment analyse [options]
"""
import argparse
import collections
import functools
import json
import os
import sys
import uuid

from langsteer import pipeline
from langsteer.languages import LANGS
from langsteer.mgsm import KEY, PAIRS, PREFILL_ARMS, TUNE, continuation, forced
from langsteer.mgsm import results as mgsm_results
from langsteer.mmlu_prox import BOXED, LOCAL, MATH, TRANSLIT, check_cot, letter, prompt, sample, system
from langsteer.models import selected
from langsteer.paths import RESULTS

MODEL = selected()
RES = RESULTS / "mmlu_prox" / MODEL
ARMS = ("cot", "instruction", "instruction_steer_prompt", "instruction_en", "recover", "instruction_system",
        "instruction_target", "instruction_prefill", "instruction_steer_prompt_prefill", "lape", "recover_prefill",
        "lape_prefill")
BASELINES = ("recover", "lape", "recover_prefill", "lape_prefill")  # every position steered, at their MGSM settings
DEFAULT_ARMS = ARMS[:5]  # run: the others only when asked for (--arms)
STEER = ("instruction_steer_prompt", "instruction_steer_prompt_prefill")  # both at instruction_steer_prompt's setting
XL = mgsm_results(MODEL) / "generations"
CHUNK = 256  # capped responses per task of stage 2

# the options (configure)
GEN = OUT = FULL = None  # the generations, the summary, the whole-sample generations (with --first)
BOXED_FORMAT = POOL = STAGED = False
FIRST = FIRST_CAP = None
MAX_NEW = 2048
RUN = TUNE  # the pairs of the instruction and steering arms


def configure(a):
    """Set the options of the command line (see the module docstring)."""
    global GEN, OUT, FULL, BOXED_FORMAT, POOL, STAGED, FIRST, FIRST_CAP, MAX_NEW, RUN
    STAGED, FIRST_CAP, MAX_NEW = a.first_cap is not None, a.first_cap, a.max_new
    BOXED_FORMAT, POOL = a.format == "boxed", a.pool
    suffix = ("" if a.max_new == 2048 else f"_{a.max_new}") + (f"_from{a.first_cap}" if STAGED else "")
    suffix += "_boxed" if BOXED_FORMAT else ""  # before FULL: never reuse generations of the other prompt
    FIRST, FULL = a.first, RES / "generations" / f"pilot{suffix}"
    suffix += f"_first{a.first}" if a.first else ""
    RUN = PAIRS if a.pairs == "all" else TUNE
    GEN, OUT = RES / "generations" / f"pilot{suffix}", RES / f"pilot{suffix}{'_all' if a.pairs == 'all' else ''}.json"


def units(arms=None):
    """{unit: (arm, src, tgt)}: cot in each language (tgt = src), the other arms on each pair of RUN, for the given
    arms (all by default)."""
    arms = arms or ARMS
    u = {f"cot_{L}": ("cot", L, L) for L in LANGS} if "cot" in arms else {}
    u.update({f"{a}_{KEY[p]}": (a, *p) for a in arms if a != "cot" for p in RUN})
    return u


# ---------------------------------------------------------------- settings
@functools.cache
def setting(arm):
    """(layer, alpha) of the arm for the output: POLS at the (layer, alpha) chosen on MGSM dev, ReCoVeR at its alpha
    chosen on MGSM dev, all blocks; LAPE at its configuration chosen on MGSM dev (its name in place of alpha)."""
    if arm in STEER:
        ch = json.loads((XL / "chosen.json").read_text())["instruction_steer_prompt"]
        return ch["layer"], ch["alpha"]
    arm = arm.removesuffix("_prefill") if arm in BASELINES else arm
    if arm in ("recover", "lape"):
        ch = json.loads((XL / arm / "chosen.json").read_text())
        return "all", ch["alpha"] if arm == "recover" else ch["config"]
    return None, None


@functools.cache
def means(arm):
    import torch
    return torch.load(XL / ("recover/vectors.pt" if arm in ("recover", "recover_prefill") else "vectors.pt"))


@functools.cache
def lape_config():
    from lape.hooks import Lape
    return Lape.chosen(MODEL, json.loads((XL / "lape" / "chosen.json").read_text()))


def intervention(rows):
    """The intervention of rows ({id, arm, src, tgt}; one arm) at the arm's setting, or None for an unsteered arm."""
    arm = rows[0]["arm"]
    if arm in ("lape", "lape_prefill"):  # the pair, for the neurons of S and T
        from lape.hooks import Neurons
        return Neurons(lape_config(), [(r["src"], r["tgt"]) for r in rows])
    if arm in ("recover", "recover_prefill"):  # [n_layers + 1, d]: r_T - r_S at every hidden state
        from recover.hooks import Recover
        from recover.vectors import vector
        ch = json.loads((XL / "recover" / "chosen.json").read_text())
        return Recover([vector(means(arm), r["src"], r["tgt"]) for r in rows], ch["alpha"], ch["restore_norm"])
    if arm in STEER:  # as on MGSM
        from pols.hooks import Steer
        layer, alpha = setting(arm)
        mu = means(arm)
        return Steer(layer, [alpha * (mu[r["tgt"]][layer] - mu[r["src"]][layer]) for r in rows], prompt_only=True)
    return None


def fit(M, texts, max_new, frac=0.6):
    """The most rows per batch whose KV cache at full length (the longest prompt + max_new) takes at most frac of
    the GPU memory free now (the rest: the prefill's activations, the allocator's slack), at most 512. A decoding
    step costs about the same for few rows as for many (it is bound by the weights' reads and Python), so the fewer
    batches the better."""
    import torch
    c = M.model.config.get_text_config()
    head_dim = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    per_token = 2 * c.num_hidden_layers * c.num_key_value_heads * head_dim * 2  # K and V, bf16
    longest = max(len(M.tok(t, add_special_tokens=False).input_ids) for t in texts) + 64  # + the chat template
    torch.cuda.empty_cache()  # free = what this process has cached but not used, too
    free = torch.cuda.mem_get_info()[0]
    return max(1, min(512, int(frac * free / (per_token * (longest + max_new)))))


# ---------------------------------------------------------------- generation
@functools.cache
def model():
    from langsteer.model import Model
    return Model(MODEL)


def write(path, rows):
    """Atomic, and never over an existing file (two workers of the same task: the first one's output stays)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    try:
        os.link(tmp, path)
    except FileExistsError:
        pass
    tmp.unlink()


load = pipeline.load_jsonl


def unit_path(name):
    """The file of a unit's generation: stage 1 (when staged) or final, here or in the whole-sample folder (with
    --first), whichever exists; else where it is written."""
    out = (GEN / "stage1" if STAGED else GEN) / f"{name}.jsonl"
    return next((p for d in ((GEN / "stage1") if STAGED else GEN, GEN, FULL) if (p := d / f"{name}.jsonl").exists()),
                out)


def run_units(names):
    """Generate units of one arm (one, or with --pool all of them in one call) and write each unit's file."""
    M, us = model(), units()
    arm = us[names[0]][0]
    assert all(us[n][0] == arm for n in names)
    rows = [dict(r, arm=arm, src=us[n][1], tgt=us[n][2], unit=n) for n in names for r in sample(FIRST)]
    texts = [prompt(arm, r, r["src"], r["tgt"], BOXED_FORMAT) for r in rows]
    layer, alpha = setting(arm)
    max_new = FIRST_CAP or MAX_NEW
    batch = fit(M, texts, max_new, 0.5 if arm in BASELINES else 0.6)
    print(",".join(names), "batch", batch, flush=True)
    sys_ = [system(arm, r["src"], r["tgt"]) for r in rows]
    # a forced start (PREFILL_ARMS) is part of the answer: of its tokens (n_tokens, the cap) and of the ids a
    # capped response is continued from in stage 2
    fs = [forced(arm, r["tgt"]) for r in rows]
    pre = [M.tok(f, add_special_tokens=False).input_ids if f else [] for f in fs]
    res = M.generate(texts, intervention(rows), system=sys_, prefix=pre if arm in PREFILL_ARMS else None,
                     return_ids=True, max_new=max_new, max_batch=batch)
    out = [dict(id=r["id"], category=r["category"], subset=r["subset"], src=r["src"], tgt=r["tgt"], lang=r["tgt"],
                arm=arm, layer=layer, alpha=alpha, answer=r["answer"], n_options=len(r["text"][r["src"]][1]),
                input=x, response=o[0], n_tokens=len(f) + o[1], capped=o[2]) | ({"system": s} if s else {})
           | ({"forced": t} if t else {}) | ({"ids": f + o[-1]} if STAGED and o[2] else {})
           for r, x, s, t, f, o in zip(rows, texts, sys_, fs, pre, res)]
    for n in names:  # the last one last: its file marks the pooled task done
        rs = [o for o, r in zip(out, rows) if r["unit"] == n]
        write((GEN / "stage1" if STAGED else GEN) / f"{n}.jsonl", rs)
        print(f"{n}: capped {sum(r['capped'] for r in rs)} | {rs[0]['response'][:80]!r}", flush=True)


def run_chunk(name, path, todo):
    """Continue capped stage-1 responses of one arm from their stage-1 tokens (forced: not steered by the
    prompt-only arms, steered as at every generated token by ReCoVeR and LAPE) to MAX_NEW new tokens in all."""
    M = model()
    rows = [load(GEN / "stage1" / f"{n}.jsonl")[k] for n, k in todo]
    batch = fit(M, [r["input"] for r in rows], MAX_NEW, 0.5 if rows[0]["arm"] in BASELINES else 0.6)
    print(name, "batch", batch, flush=True)
    res = M.generate([r["input"] for r in rows], intervention(rows), system=[r.get("system") for r in rows],
                     prefix=[r["ids"] for r in rows], max_new=MAX_NEW, max_batch=batch)
    # n_tokens: the stage-1 tokens + the continuation's
    write(path, [dict(unit=n, index=k, response=o, n_tokens=len(r["ids"]) + m, capped=cp)
                 for (n, k), r, (o, m, cp, _) in zip(todo, rows, res)])
    print(f"{name}: {len(rows)} continued, still capped {sum(x[2] for x in res)}", flush=True)


def chunks(arm):
    """The arm's capped stage-1 responses as [(unit, row index)] chunks (all its stage-1 units must exist)."""
    todo = [(n, k) for n in units((arm,)) for k, r in enumerate(load(GEN / "stage1" / f"{n}.jsonl")) if r["capped"]]
    return [todo[i:i + CHUNK] for i in range(0, len(todo), CHUNK)]


def generate_tasks(arms):
    us = units(arms)
    tasks = [(n, unit_path(n)) for n in us]
    if POOL:  # one task per arm: its units not done, in one generate call (done when the last unit's file exists)
        out = []
        for arm in arms:
            todo = [n for n, p in tasks if us[n][0] == arm and not p.exists()]
            if todo:
                out.append(pipeline.Task(f"pool_{arm}", unit_path(todo[-1]), functools.partial(run_units, todo)))
        return out
    return [pipeline.Task(n, p, functools.partial(run_units, [n])) for n, p in tasks]


def continue_tasks(arms):
    out = []
    for arm in arms:
        names = [n for n, (a, _, _) in units(arms).items() if a == arm]
        if STAGED and not all((GEN / f"{n}.jsonl").exists() for n in names):
            for c, ch in enumerate(chunks(arm)):
                path = GEN / "stage2" / f"{arm}_{c:04d}.jsonl"
                out.append(pipeline.Task(f"{arm}_{c:04d}", path, functools.partial(run_chunk, f"{arm}_{c:04d}",
                                                                                   path, ch)))
    return out


def stages(arms):
    return [pipeline.Stage("generate", lambda: generate_tasks(arms)),
            pipeline.Stage("continue", lambda: continue_tasks(arms)),
            pipeline.Stage("analyse", lambda: [pipeline.Task("analyse", OUT, analyse, gpu=False)], gpu=False)]


def merge(arms):
    """Staged only: the final units of every arm whose capped stage-1 responses are all continued, the stage-1
    responses with the capped ones replaced by their continuations, from any stage-2 file (the per-arm chunks, and
    the pooled chunk*.jsonl of the first three arms' run). A continuation longer than MAX_NEW tokens (some ran to
    8192 before the cap was set to 4096) is cut to MAX_NEW and capped: greedy decoding makes its first MAX_NEW
    tokens those of a run to MAX_NEW, and whether a response finishes within MAX_NEW is exact (n_tokens); only the
    cut text is re-tokenized, which matters just for the language of capped responses (scored wrong anyway)."""
    if not STAGED:
        return
    cont = {}
    for f in sorted((GEN / "stage2").glob("*.jsonl")):
        for x in load(f):
            assert (x["unit"], x["index"]) not in cont, (f, x["unit"], x["index"])
            cont[x["unit"], x["index"]] = x
    tok = None
    for arm in arms:
        names = list(units((arm,)))
        if all((GEN / f"{n}.jsonl").exists() for n in names) or not all((GEN / "stage1" / f"{n}.jsonl").exists()
                                                                         for n in names):
            continue
        rows = {n: load(GEN / "stage1" / f"{n}.jsonl") for n in names}
        capped = {(n, k) for n, rs in rows.items() for k, r in enumerate(rs) if r["capped"]}
        if not capped <= cont.keys():
            continue
        for n, k in capped:
            r, x = rows[n][k], cont[n, k]
            # the continuation is generated from r["ids"] itself; this only checks that it is matched to its row.
            # Stage-1 text cut inside a multi-byte character decodes it as U+FFFD, which the continuation's text
            # (decoded with the bytes that follow) has as the real character, so compare the text before it only
            # (Gemma-3-12B, boxed, instruction_en_de-ja row 218: a degenerate response, capped at 4096 either way)
            assert "ids" in r and x["response"].startswith(r["response"][:50].split("�")[0])
            r.update(response=x["response"], n_tokens=x["n_tokens"], capped=x["capped"])
            if r["n_tokens"] > MAX_NEW:
                if tok is None:
                    from transformers import AutoTokenizer

                    from langsteer.models import MODELS
                    tok = AutoTokenizer.from_pretrained(MODELS[MODEL]["hf"])
                ids = tok(r["response"], add_special_tokens=False).input_ids[:MAX_NEW]
                r.update(response=tok.decode(ids, skip_special_tokens=True).strip(), n_tokens=MAX_NEW, capped=True)
        for n, rs in rows.items():
            write(GEN / f"{n}.jsonl", [{k: v for k, v in r.items() if k != "ids"} for r in rs])


# ---------------------------------------------------------------- analysis
def analyse():
    merge(ARMS)
    from langsteer.judge import judge, letters
    opts = {r["id"]: r for r in sample(FIRST)}
    # the units generated so far (an arm may not be run on the whole sample)
    files = [p for name in units() if (p := next((d / f"{name}.jsonl" for d in (GEN, FULL)
                                                 if (d / f"{name}.jsonl").exists()), None))]
    rows = [r for p in files for l in open(p) if (r := json.loads(l))["id"] in opts]

    def judged(r, strip):
        """The MGSM judge on the response without its LaTeX maths (MATH); with strip, lines that are mostly a quoted
        option in S are removed too."""
        resp = MATH.sub(" ", continuation(r))  # without a forced start
        if strip:
            o = [" ".join(letters(MATH.sub(" ", x)).split()) for x in opts[r["id"]]["text"][r["src"]][1]]
            o = [x for x in o if len(x) >= 8]
            keep = []
            for l in resp.split("\n"):
                t = " ".join(letters(l).split())
                if not any(x in t and len(x) >= 0.5 * len(t) for x in o):
                    keep.append(l)
            resp = "\n".join(keep)
        return judge(resp, r["lang"])

    out = {}
    for r in rows:
        # a capped response has no final answer: any letter in it is from the middle of the reasoning
        boxes = BOXED.findall(r["response"])
        r["boxes"] = len(set(boxes))  # distinct letters boxed
        if r["capped"]:
            r["pred"], r["parse"] = None, "capped"
        elif BOXED_FORMAT:  # the format asked for, and nothing else (its letter in T's script: TRANSLIT)
            local = LOCAL.findall(r["response"])
            local = TRANSLIT.get(local[-1]) if local and not boxes else None
            r["pred"], r["parse"] = ((boxes[-1], "boxed") if boxes else (local, "local") if local else
                                     (None, "local_unread") if LOCAL.search(r["response"]) else (None, None))
        else:
            r["pred"], r["parse"] = letter(r["response"], opts[r["id"]]["text"][r["src"]][1])
        r["correct"] = r["pred"] == r["answer"]
        r["in_lang"], r["english"] = judged(r, False)
        r["in_lang_stripped"] = judged(r, True)[0]
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["subset"], r["arm"], f"{r['src']}-{r['tgt']}")].append(r)
        g[(r["subset"], r["arm"], "all")].append(r)
        if r["arm"] != "cot":  # the pairs the steering setting was tuned on (on MGSM) and the other 99
            g[(r["subset"], r["arm"], "tune" if (r["src"], r["tgt"]) in TUNE else "held_out")].append(r)
    for (subset, arm, pair), rs in sorted(g.items()):
        n = len(rs)
        s = dict(n=n, accuracy=sum(r["correct"] for r in rs) / n,
                 in_lang=sum(r["in_lang"] for r in rs) / n,
                 success=sum(r["correct"] and r["in_lang"] for r in rs) / n,
                 in_lang_stripped=sum(r["in_lang_stripped"] for r in rs) / n,
                 english=sum(r["english"] for r in rs) / n, capped=sum(r["capped"] for r in rs) / n,
                 unparsed=sum(r["pred"] is None and not r["capped"] for r in rs) / n,
                 text=sum(r["parse"] == "text" for r in rs) / n,
                 last=sum(r["parse"] == "last" for r in rs) / n,
                 local=sum(r["parse"] == "local" for r in rs) / n,
                 local_unread=sum(r["parse"] == "local_unread" for r in rs) / n,
                 boxed=sum(r["boxes"] > 0 for r in rs if not r["capped"]) / max(1, sum(not r["capped"] for r in rs)),
                 several_boxed=sum(r["boxes"] > 1 for r in rs) / n,
                 median_tokens=sorted(r["n_tokens"] for r in rs)[n // 2])
        out.setdefault(subset, {}).setdefault(arm, {})[pair] = s
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    # per item, for the paired tests (langsteer.mmlu_prox.tests): subset -> arm -> pair -> [[id, correct, in T], ...]
    items = {}
    for (subset, arm, pair), rs in g.items():
        if "-" in pair:
            items.setdefault(subset, {}).setdefault(arm, {})[pair] = sorted(
                [r["id"], bool(r["correct"]), bool(r["in_lang"])] for r in rs)
    OUT.with_name(OUT.stem + "_items.json").write_text(json.dumps(items) + "\n")
    for subset in out:
        print(f"\n{subset}: arm, pair: success / accuracy / in-lang (options stripped) / English / capped / "
              f"unparsed (not capped) / by option text / by last paragraph / boxed (not capped) / several boxed")
        for arm in (a for a in ARMS if a in out[subset]):
            for pair, s in out[subset][arm].items():
                print(f"  {arm:11s} {pair:6s} {s['success']:.3f} / {s['accuracy']:.3f} / {s['in_lang']:.3f} "
                      f"({s['in_lang_stripped']:.3f}) / {s['english']:.3f} / {s['capped']:.3f} / "
                      f"{s['unparsed']:.3f} / {s['text']:.3f} / {s['last']:.3f} / {s['boxed']:.3f} / "
                      f"{s['several_boxed']:.3f}")


def options(ap):
    """The options shared by every command that reads a run (also langsteer.mmlu_prox.tests)."""
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--first", type=int)
    ap.add_argument("--first-cap", type=int)
    ap.add_argument("--pairs", choices=("tune", "all"), default="tune")
    ap.add_argument("--format", choices=("free", "boxed"), default="free",
                    help="boxed: ask for the answer as \\boxed{X} and score the last one (outputs *_boxed)")
    ap.add_argument("--pool", action="store_true", help="work: all units of an arm in one generate call")
    return ap


def main():
    ap = options(argparse.ArgumentParser())
    ap.add_argument("stage", choices=("work", "analyse"))
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS),
                    help="work: comma-separated arms (default: the first five)")
    a = ap.parse_args()
    configure(a)
    arms = tuple(a.arms.split(","))
    assert set(arms) <= set(ARMS), arms
    if a.stage == "analyse":
        return analyse()
    check_cot()
    sys.exit(pipeline.work(stages(arms), GEN / "claims", prepare=model))


if __name__ == "__main__":
    main()
