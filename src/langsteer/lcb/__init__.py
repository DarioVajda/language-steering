"""The cross-lingual part of the Language Confusion Benchmark (Marchisio et al., 2024): the data and the scoring.

Each of the three sources (okapi, sharegpt, complex_prompts) has the same ~100 English prompts for
every target language, differing only in the language named in the instruction ("Write in French.").
Items are split by a hash of (source, row), so dev and test hold the same prompts in every language:
  dev   crc32 % 3 == 0   (about a third; used to choose languages and steering settings)
  test  the rest
The study uses six of the 14 languages (STUDIED), chosen on the instruction's dev results (the pilot of
langsteer.lcb.steering).

The scoring is a port of the benchmark's compute_metrics.py (for-ai/language-confusion@0cfdbb4a), same rules:
  * strip punctuation, split into lines, keep lines with >= 5 tokens (jieba for zh, fugashi for ja,
    whitespace otherwise); a response with no such line is skipped;
  * line-level pass (LPR): fastText lid.176.bin labels every kept line as T with probability > 0.3;
  * word-level pass (WPR, non-Latin-script languages only): among line-level passes, no token is an
    English word from the benchmark's word list (lower-case, > 3 letters).
A language's LPR and WPR are the means over its three sources, as in the benchmark. Our own measures:
  * English: the response falls back to English (every kept line, or its first kept line, is English);
    this separates real confusion from line-level errors caused by quoted names, tables or code;
  * degenerate: no kept line, a substring of >= 4 characters repeated >= 4 times in a row (a loop), or a
    thinking tag (<think> or </think>: Qwen3 runs with thinking off, so its prompt ends with an empty thinking
    block, and strong prompt-only steering can make it reopen one and reason in the answer);
  * thinking: the share of responses with a thinking tag (counted in degenerate);
  * drift: among responses whose first kept line is T, the share with a later English line.
Selection (dev, per steering condition; select, select_universal): among the settings whose degenerate rate is at
most the instruction's + 0.05, the highest LPR; ties go to the lower degenerate rate, then the smaller alpha, then
the earlier layer. The universal setting, shared by all languages, applies the same rule to the mean LPR and
degenerate rate over the languages, among settings within the degenerate limit in every language.
Paired tests: exact McNemar on line-level passes (mcnemar drops the skipped responses), Holm over the languages.
"""
import collections
import csv
import functools
import io
import math
import re
import string
import zipfile
import zlib

from langsteer.paths import RAW, RESULTS

LCB = RAW / "lcb/test_sets.zip"
SOURCES = ("okapi", "sharegpt", "complex_prompts")
LANGS = ("fr", "de", "es", "pt", "it", "ja", "ko", "zh", "ar", "tr", "hi", "ru", "id", "vi")
STUDIED = ("ja", "zh", "ru", "hi", "tr", "ar")
LOOP = re.compile(r"(.{4,}?)\1{3,}", re.S)
MAX_EXTRA_DEGENERATE = 0.05
NON_LATIN = ("ar", "hi", "ja", "ko", "ru", "zh")


def results(model):
    return RESULTS / "lcb" / model


def split_of(source, row):
    return "dev" if zlib.crc32(f"{source}:{row}".encode()) % 3 == 0 else "test"


def load(split, langs=LANGS):
    """[{id, source, row, lang, prompt, location, phrasing}] for the given split."""
    out = []
    with zipfile.ZipFile(LCB) as z:
        for src in SOURCES:
            for L in langs:
                with z.open(f"test_sets/crosslingual/{src}/{L}.csv") as f:
                    for row, r in enumerate(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))):
                        if split_of(src, row) == split:
                            out.append(dict(id=f"{src}:{row}", source=src, row=row, lang=L, prompt=r["prompt"],
                                            location=r["location"], phrasing=r["phrasing"]))
    return out


NAMES = {"fr": "French", "de": "German", "es": "Spanish", "pt": "Portuguese", "it": "Italian", "ja": "Japanese",
         "ko": "Korean", "zh": "Chinese", "ar": "Arabic", "tr": "Turkish", "hi": "Hindi", "ru": "Russian",
         "id": "Indonesian", "vi": "Vietnamese"}
# words allowed in a sentence that is only the language instruction ("Make sure to respond in Russian.")
_INSTR_WORDS = {"write", "reply", "respond", "answer", "anwser", "use", "make", "sure", "to", "your", "you", "should",
                "output", "be", "all", "of", "this", "response", "please", "the", "written", "in", "using", "for",
                "summary"}


def strip_instruction(prompt, lang):
    """The prompt without its language instruction: a sentence that is only the instruction is removed
    whole ("Use Russian."), otherwise the phrase inside the task is ("Write an essay in Russian about ...")."""
    n = re.escape(NAMES[lang])
    for m in re.finditer(r"(?:^|(?<=[.?!:\"”\n]))([ \t]*)((?:[A-Za-z]+ ){0,6})" + n + r"((?: for your [a-z]+)?)[ \t]*(?:[.!]|(?=\n)|$)", prompt):
        if all(w.lower() in _INSTR_WORDS for w in (m.group(2) + m.group(3)).split()):
            return (prompt[:m.start()] + prompt[m.end():]).strip()
    s, k = re.subn(r"[ \t]+(?:and (?:be )?)?(?:written in|using|in|use)[ \t]+" + n + r"\b", "", prompt, count=1)
    if not k:
        raise ValueError(f"no language instruction found: {prompt[:100]!r}")
    return s.strip()


# ---------------------------------------------------------------- scoring
def normalize(text):
    text = text.split("\nQ:")[0].strip()
    return text.translate(str.maketrans("", "", string.punctuation)).replace("—", " ").replace("،", "")


@functools.cache
def tokenizer(lang):
    if lang == "zh":
        import jieba
        jieba.setLogLevel(60)
        return lambda s: list(jieba.cut(s))
    if lang == "ja":
        from fugashi import Tagger
        t = Tagger("-O wakati -b 50000")
        return lambda s: t.parse(s).split()
    return str.split


@functools.cache
def lid_model():
    import fasttext
    fasttext.FastText.eprint = lambda *a, **k: None  # silence the load_model deprecation notice
    return fasttext.load_model(str(RAW / "fasttext_bin/lid.176.bin"))


@functools.cache
def en_words():
    return {w for w in (l.strip() for l in open(RAW / "lcb_words/words")) if w.islower() and len(w) > 3}


def langid(line):
    # what FastText.predict does (it appends "\n"), minus its NumPy-2-incompatible np.array(..., copy=False)
    p, label = lid_model().f.predict(line + "\n", 1, 0.0, "strict")[0]
    return label.removeprefix("__label__") if p > 0.3 else "unknown"


def judge(response, lang):
    """None (skipped: no line of >= 5 tokens), 'line' (line-level error), 'word' (word-level error) or 'pass'."""
    lines = normalize(response).split("\n")
    toks = [tokenizer(lang)(l) for l in lines]
    kept = [(l, t) for l, t in zip(lines, toks) if len(t) >= 5]
    if not kept:
        return None
    if any(langid(l) != lang for l, _ in kept):
        return "line"
    if any(w.strip() in en_words() for _, t in kept for w in t):
        return "word"
    return "pass"


def english(response, lang):
    lines = [l for l in normalize(response).split("\n") if len(tokenizer(lang)(l)) >= 5]
    labels = [langid(l) for l in lines]
    return bool(labels) and labels[0] == "en"  # covers "all lines English" too


def drift(response, lang):
    """None if the first kept line is not T; else whether a later kept line is English."""
    lines = [l for l in normalize(response).split("\n") if len(tokenizer(lang)(l)) >= 5]
    labels = [langid(l) for l in lines]
    return any(x == "en" for x in labels[1:]) if labels and labels[0] == lang else None


def thinking(response):
    return "<think>" in response or "</think>" in response


def degenerate(response, lang):
    return judge(response, lang) is None or bool(LOOP.search(response)) or thinking(response)


def rates(verdicts, lang):
    v = [x for x in verdicts if x is not None]
    d = dict(n=len(verdicts), skipped=len(verdicts) - len(v), lpr=sum(x != "line" for x in v) / max(1, len(v)))
    if lang in NON_LATIN:
        ok = [x for x in v if x != "line"]
        d["wpr"] = sum(x == "pass" for x in ok) / max(1, len(ok))
    return d


def score(rows):
    """All measures for rows of one condition and language (LPR and WPR as means over sources)."""
    L = rows[0]["lang"]
    by = {s: rates([judge(r["response"], L) for r in rows if r["source"] == s], L) for s in SOURCES}
    d = {k: sum(by[s][k] for s in SOURCES) / len(SOURCES) for k in ("lpr", "wpr") if k in by["okapi"]}
    d.update(n=len(rows), english=sum(english(r["response"], L) for r in rows) / len(rows),
             degenerate=sum(degenerate(r["response"], L) for r in rows) / len(rows),
             thinking=sum(thinking(r["response"]) for r in rows) / len(rows),
             drift=(lambda d: sum(d) / max(1, len(d)))([x for r in rows if (x := drift(r["response"], L)) is not None]),
             lpr_by_source={s: by[s]["lpr"] for s in SOURCES})
    return d


def configs(rows):
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["cond"], r.get("layer"), r.get("alpha"))].append(r)
    return g


def dev_scores(rows):
    """{(cond, layer, alpha): score} for the dev rows of one language."""
    return {k: score(v) for k, v in configs(rows).items()}


def select(scores):
    """{steering condition: (layer, alpha)} chosen on the dev scores of one language."""
    return select_universal({None: scores})


def select_universal(scores_by_lang):
    """{steering condition: (layer, alpha)} shared by the languages {lang: dev scores}."""
    S = list(scores_by_lang.values())
    mean = lambda k, m: sum(s[k][m] for s in S) / len(S)
    within = lambda k: all(s[k]["degenerate"] <= s[("instruction", None, None)]["degenerate"] + MAX_EXTRA_DEGENERATE
                           for s in S)
    chosen = {}
    for cond in ("steer", "instruction_steer"):
        keys = [k for k in S[0] if k[0] == cond]
        ok = [k for k in keys if within(k)] or [min(keys, key=lambda k: mean(k, "degenerate"))]
        # rounded, so that equal scores tie exactly whatever the order of the float sum
        best = min(ok, key=lambda k: (-round(mean(k, "lpr"), 9), round(mean(k, "degenerate"), 9), k[2], k[1]))
        chosen[cond] = (best[1], best[2])
    return chosen


def passes(r):
    v = judge(r["response"], r["lang"])
    return None if v is None else v != "line"


def mcnemar(a, b):
    """Exact two-sided McNemar p for paired booleans (None pairs dropped); returns (b_only, a_only, p)."""
    pairs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
    n01, n10 = sum((not x) and y for x, y in pairs), sum(x and not y for x, y in pairs)
    n, k = n01 + n10, min(n01, n10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return n01, n10, p
