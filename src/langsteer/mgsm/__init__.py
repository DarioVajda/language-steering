"""Cross-lingual MGSM: the question in a source language S, the answer wanted in a target language T (zero-shot),
for all 110 ordered pairs of the 11 MGSM languages (English included, as any other language).

MGSM (Shi et al., 2023): the 250 test items in 11 languages, the dev/test split and the answer parser. The rows are
read from the raw parquet files (python -m langsteer.data mgsm): {"id": "mgsm-0000", "answer": 18,
"text": {lang: {"question": ...}}}, parallel by index in every language. split() sorts them by crc32(id); the first
N_DEV are dev, the other 200 test, the same items in every language.

Tuning pairs (TUNE): 11 pairs drawn before any generation, with a fixed seed, uniformly among the assignments in which
every language is the source of exactly one pair and the target of exactly one, and no pair is tuned in both
directions. Every setting (of POLS, of the baselines) is chosen on their dev items; the other 99 pairs (HELD) are
held out.

The prompts of every arm of the studies (prompt, system, forced):
  source                    the question in S (the reference; target language S)
  native                    the question in T
  instruction               the S question + "\n\n" + "Answer in <T>." written in S (INSTRUCTION[S][T])
  instruction_en            the same, with the instruction in English ("Answer in <T>.", ENGLISH[T])
  instruction_system        the S question, with INSTRUCTION[S][T] as a system message
  instruction_target        the S question + "\n\n" + "Answer in <T>." written in T (TARGET[T]; for T = en the
                            instruction_en prompt)
  instruction_first         INSTRUCTION[S][T] + "\n\n" + the S question (the instruction before the question)
  steer, steer_prompt       the S question (steered)
  instruction_*             (any other) the instruction prompt
The arms of PREFILL_ARMS have their answer started by COT[T] ("Let's think step by step." in T, forced as a prefix:
the model continues it); their language is judged on the continuation only (continuation), so that the forced
phrase cannot count as being in T.

results(model) is the folder of a model's MGSM results, experiments/results/mgsm/<model>/; its generations/ (not in
the repository) holds the generated answers.
"""
import random
import re
import zlib

import pandas as pd

from langsteer.languages import COT, ENGLISH, INSTRUCTION, LANGS, TARGET
from langsteer.paths import RAW, RESULTS

N_DEV = 50


def number(x):
    x = float(x)
    return int(x) if x.is_integer() else x


def load():
    test = {L: pd.read_parquet(RAW / f"mgsm/{L}/test-00000-of-00001.parquet") for L in LANGS}
    for L, d in test.items():
        assert list(d.answer_number) == list(test["en"].answer_number), f"mgsm: {L} not parallel with en"
    return [{"id": f"mgsm-{i:04d}", "answer": number(test["en"].answer_number[i]),
             "text": {L: {"question": test[L].question[i]} for L in LANGS}}
            for i in range(len(test["en"]))]


# A number in any locale: groups of three split by ",", "." or a space ("1,234", "1.234.567", "6 277"), then an
# optional decimal part ("26,00", "2.5"). \d also matches native digits (৩২).
SEP = "[    ]"
NUM = re.compile(rf"-?\d+(?:(?:,|\.|{SEP})\d{{3}}(?!\d))*(?:[.,]\d+)?")
MARK = re.compile(r"Final answer\s*[:：]\s*[*$€£]*\s*")


def to_float(tok):
    """Locale-aware: "1,234" and "1.234.567" are thousands, "26,00" and "12,8" decimal commas."""
    t = re.sub(SEP, "", tok)
    if "," in t and "." in t:  # the later mark is the decimal one
        t = t.replace(".", "").replace(",", ".") if t.rfind(",") > t.rfind(".") else t.replace(",", "")
    elif "," in t:
        t = t.replace(",", "") if re.fullmatch(r"-?\d{1,3}(,\d{3})+", t) else t.replace(",", ".")
    elif t.count(".") > 1:
        t = t.replace(".", "")
    try:
        return float(t)
    except ValueError:
        return None


def parse(response):
    """The number right after the last "Final answer:", else the last number in the response. Locale-aware, so
    de/es/fr/ru number formats ("26,00", "6 277") are not misread."""
    marks = list(MARK.finditer(response))
    if marks and (m := NUM.match(response, marks[-1].end())):
        return to_float(m.group())
    nums = NUM.findall(response)
    return to_float(nums[-1]) if nums else None


class MGSM:
    """MGSM().rows: the items (load); MGSM().parse(response): the predicted number (parse)."""

    def __init__(self):
        self.rows = load()

    parse = staticmethod(parse)


def split():
    """{"dev": [row], "test": [row]}: the MGSM rows sorted by crc32(id), the first N_DEV are dev."""
    rows = sorted(MGSM().rows, key=lambda r: (zlib.crc32(r["id"].encode()), r["id"]))
    return {"dev": rows[:N_DEV], "test": rows[N_DEV:]}


# ---------------------------------------------------------------- pairs
PAIRS = tuple((s, t) for s in LANGS for t in LANGS if t != s)
KEY = {p: f"{p[0]}-{p[1]}" for p in PAIRS}


def draw_tuning(seed=0):
    """Rejection sampling: a uniform shuffle, kept if no language maps to itself or back to its own source."""
    rng = random.Random(seed)
    while True:
        p = list(LANGS)
        rng.shuffle(p)
        m = dict(zip(LANGS, p))
        if all(m[a] != a and m[m[a]] != a for a in LANGS):
            return tuple(m.items())


TUNE = draw_tuning()
HELD = tuple(p for p in PAIRS if p not in TUNE)


def results(model):
    return RESULTS / "mgsm" / model


# ---------------------------------------------------------------- prompts
# the arms whose answer starts with COT[T]: the instruction (prompt variants), POLS and the baselines with the prefill
PREFILL_ARMS = ("instruction_prefill", "instruction_steer_prompt_prefill", "recover_prefill", "lape_prefill")


def prompt(arm, row, src, tgt):
    """The user message."""
    if arm == "native":
        return row["text"][tgt]["question"]
    q = row["text"][src]["question"]
    if arm == "instruction_target":
        return f"{q}\n\n{TARGET[tgt]}"
    if arm == "instruction_first":
        return f"{INSTRUCTION[src][tgt]}\n\n{q}"
    if arm.startswith("instruction_en"):
        return f"{q}\n\n{ENGLISH[tgt]}"
    if arm.startswith("instruction") and arm != "instruction_system":
        return f"{q}\n\n{INSTRUCTION[src][tgt]}"
    return q  # source, steer, steer_prompt, instruction_system


def system(arm, src, tgt):
    """The system message, or None."""
    return INSTRUCTION[src][tgt] if arm == "instruction_system" else None


def forced(arm, tgt):
    """The forced start of the answer (text), or None."""
    return COT[tgt] if arm in PREFILL_ARMS else None


def continuation(r):
    """The part of a row's response the model generated: without the forced start, if any."""
    f = r.get("forced")
    if not f:
        return r["response"]
    assert r["response"].startswith(f), (r["id"], r["response"][:80])
    return r["response"][len(f):]


def accuracy(rows):
    return sum(r["pred"] is not None and abs(r["pred"] - r["answer"]) < 1e-6 for r in rows) / len(rows)
