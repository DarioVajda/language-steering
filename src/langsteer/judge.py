"""Scoring: is an answer correct, and is it in the target language T?

Main measure, "success": the answer is correct AND the response is in T.
  * correct: the predicted number (langsteer.mgsm.parse; for MMLU-ProX the option letter) equals the gold answer;
  * in T: every character that is a digit, punctuation or symbol becomes a space (equations and amounts carry
    no language), then
      - fastText lid.176.bin labels the whole response (its lines joined) as T with probability > 0.3, and
      - for T != English, no line of >= 5 words is labelled English with probability > 0.5 (a switch to English
        part-way). Words come from jieba (zh), fugashi (ja), pythainlp (th), else whitespace, where a word
        must have >= 2 letters (so variable names and units like "x" or "h" do not make a line).
    Line-level labels alone (as in the Language Confusion Benchmark) are not used: fastText often gives short
    Swahili lines a wrong or low-confidence label, so it rejected correct Swahili answers.
"""
import functools
import json
import re
import unicodedata

import fasttext

from langsteer.paths import RAW

fasttext.FastText.eprint = lambda *a, **k: None  # silence the load_model deprecation notice
LID = fasttext.load_model(str(RAW / "fasttext_bin/lid.176.bin"))


@functools.cache
def words(lang):
    if lang == "zh":
        import jieba
        jieba.setLogLevel(60)
        return lambda s: [w for w in jieba.cut(s) if w.strip()]
    if lang == "ja":
        from fugashi import Tagger
        t = Tagger("-O wakati -b 50000")
        return lambda s: t.parse(s).split()
    if lang == "th":
        from pythainlp.tokenize import word_tokenize
        return lambda s: [w for w in word_tokenize(s) if w.strip()]
    return lambda s: [w for w in s.split() if len(w) >= 2]


def lid(text):
    """(label, probability); what FastText.predict does, minus its NumPy-2-incompatible array copy."""
    p, label = LID.f.predict(text + "\n", 1, 0.0, "strict")[0]
    return label.removeprefix("__label__"), p


def letters(line):
    return "".join(" " if unicodedata.category(ch)[0] in "NPS" else ch for ch in line)


# Gemma-3 often ends with this English template line ("Final Answer: The final answer is $\boxed{18}$"), even
# after an answer fully in T; it is not scored. No Llama-3.1 or Qwen3 response in this project contains it.
ANSWER_LINE = re.compile(r"^[\s*#]*Final Answer[\s*:]*The final answer is.*$", re.M)


@functools.cache
def judge(response, lang):
    """(in T, whole response labelled English)."""
    lines = [" ".join(letters(l).split()) for l in ANSWER_LINE.sub("", response).split("\n")]
    lines = [l for l in lines if l]
    if not lines:
        return False, False
    label, p = lid(" ".join(lines))
    in_t = label == lang and p > 0.3
    if in_t and lang != "en":
        in_t = not any(len(words(lang)(l)) >= 5 and (x := lid(l))[0] == "en" and x[1] > 0.5 for l in lines)
    return in_t, label == "en" and p > 0.3


def correct(r):
    return r["pred"] is not None and abs(r["pred"] - r["answer"]) < 1e-6


def success(r):
    return correct(r) and judge(r["response"], r["lang"])[0]


def score(rows):
    n = len(rows)
    j = [judge(r["response"], r["lang"]) for r in rows]
    return dict(n=n, success=sum(map(success, rows)) / n, accuracy=sum(map(correct, rows)) / n,
                in_lang=sum(x[0] for x in j) / n, english=sum(x[1] for x in j) / n,
                capped=sum(r["capped"] for r in rows) / n,
                median_tokens=sorted(r["n_tokens"] for r in rows)[n // 2])


def load(path):
    return [json.loads(l) for l in open(path)]
