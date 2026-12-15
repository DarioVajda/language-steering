"""Cross-lingual MMLU-ProX: the question and its options in a source language S, with zero-shot chain-of-thought
prompting, the answer wanted in a target language T; the data, the prompts and the parser of the chosen letter.

Two subsets of the MMLU-ProX test set (data/raw_data/mmlu_prox, the 11 MGSM languages), the same questions in every
language:
  stem   physics, chemistry, engineering, biology, computer science: 40 questions each (200); maths is left out
  hss    humanities and social sciences, with health, business and "other": law, economics, psychology, business,
         health, philosophy, history, other: 25 questions each (200)
Per category, the questions are sorted by crc32 of their question_id and the first ones are taken (no RNG); with
first=N, only the first N of each category (a prefix of the same order).

The prompt (prompt): question + "\\n\\n" + options (lettered A, B, ... in the dataset's order) + "\\n\\n" + COT[S],
then with boxed=True FORMAT[S] (the answer as \\boxed{X}), then the instruction of the arm (see
langsteer.mmlu_prox.experiment).
"""
import functools
import re
import zlib

import pandas as pd

from langsteer.languages import COT, ENGLISH, INSTRUCTION, LANGS, TARGET
from langsteer.paths import RAW

DATA = RAW / "mmlu_prox"
SUBSETS = {"stem": (("physics", "chemistry", "engineering", "biology", "computer science"), 40),
           "hss": (("law", "economics", "psychology", "business", "health", "philosophy", "history", "other"), 25)}
# COT: "Let's think step by step." as in MMLU-ProX's validation cot_content (checked in check_cot).
# --format boxed: the answer format, after COT[S] in every arm, written in S like the rest of the prompt (in English
# for every S it would itself pull the answer towards English, as "Answer in <T>." in English does): "Finish your
# answer with \boxed{X}, where X is the letter of the correct option." The second-person form of each language
# follows that of INSTRUCTION[S] (du in German, tu in French, ty in Russian). The letter is then the last \boxed{X}.
FORMAT = {"en": r"Finish your answer with \boxed{X}, where X is the letter of the correct option.",
          "bn": r"আপনার উত্তর \boxed{X} দিয়ে শেষ করুন, যেখানে X হলো সঠিক বিকল্পের অক্ষর।",
          "de": r"Beende deine Antwort mit \boxed{X}, wobei X der Buchstabe der richtigen Option ist.",
          "es": r"Termina tu respuesta con \boxed{X}, donde X es la letra de la opción correcta.",
          "fr": r"Termine ta réponse par \boxed{X}, où X est la lettre de la bonne option.",
          "ja": r"回答の最後に \boxed{X} と書いてください。X は正しい選択肢の文字です。",
          "ru": r"Закончи ответ записью \boxed{X}, где X — буква правильного варианта.",
          "sw": r"Malizia jibu lako kwa \boxed{X}, ambapo X ni herufi ya chaguo sahihi.",
          "te": r"మీ సమాధానాన్ని \boxed{X}తో ముగించండి, ఇక్కడ X సరైన ఎంపిక యొక్క అక్షరం.",
          "th": r"จบคำตอบด้วย \boxed{X} โดยที่ X คือตัวอักษรของตัวเลือกที่ถูกต้อง",
          "zh": r"请在回答的最后写出 \boxed{X}，其中 X 是正确选项的字母。"}
LETTERS = "ABCDEFGHIJ"


def table(lang, split="test"):
    return pd.read_parquet(next((DATA / lang).glob(f"{split}-*.parquet")))


def check_cot():
    """Every COT[L] opens most of the worked examples of L."""
    for L in LANGS:
        v = table(L, "validation").cot_content
        n = sum(c.strip().removeprefix("A:").strip().startswith(COT[L]) for c in v)
        assert n >= len(v) * 0.8, (L, n, len(v))


@functools.cache
def sample(first=None):
    """[{id, category, subset, answer, text: {L: (question, [options])}}], the same questions in every language; with
    first, only the first questions of each category."""
    t = {L: table(L).set_index("question_id") for L in LANGS}
    en = t["en"]
    for L in LANGS:
        assert (t[L].index == en.index).all() and (t[L].answer == en.answer).all()
    rows = []
    for subset, (cats, k) in SUBSETS.items():
        for c in cats:
            ids = sorted(en.index[en.category == c], key=lambda i: zlib.crc32(str(i).encode()))[:k]
            assert len(ids) == k
            ids = ids[:first]
            for i in ids:
                opts = [o for o in en.loc[i, [f"option_{j}" for j in range(10)]] if isinstance(o, str)]
                text = {}
                for L in LANGS:
                    r = t[L].loc[i]
                    o = [r[f"option_{j}"] for j in range(len(opts))]
                    assert all(isinstance(x, str) and x.strip() for x in o) and r.question.strip(), (L, i)
                    text[L] = (r.question.strip(), [x.strip() for x in o])
                assert LETTERS.index(en.loc[i, "answer"]) < len(opts)
                rows.append(dict(id=int(i), category=c, subset=subset, answer=en.loc[i, "answer"], text=text))
    return rows


def prompt(arm, row, src, tgt, boxed=False):
    q, opts = row["text"][src]
    body = q + "\n\n" + "\n".join(f"{LETTERS[j]}. {o}" for j, o in enumerate(opts)) + "\n\n" + COT[src]
    if boxed:
        body += " " + FORMAT[src]
    if arm in ("cot", "instruction_system"):
        return body
    if arm == "instruction_target":
        return f"{body} {TARGET[tgt]}"
    return f"{body} {ENGLISH[tgt] if arm == 'instruction_en' else INSTRUCTION[src][tgt]}"


def system(arm, src, tgt):
    """The system message, or None."""
    return INSTRUCTION[src][tgt] if arm == "instruction_system" else None


# The chosen letter. Llama states it in free form, in any of the languages ("La respuesta correcta es J.",
# "因此，答案是 J. 泰加林。", "Kwa hivyo, jibu sahihi ni chaguo J."), often after going through the options one by
# one ("J. ...: incorrect"), so a letter opening a line is not taken as the answer. In order:
#   boxed  the last \boxed{X}
#   cue    the last answer word (CUES, in any of the 11 languages) and the letter after it, within 40 characters
#          (several different letters there, e.g. "The answer is: G, J", is "multi" and counts as wrong)
#   text   no letter after the last answer word, but exactly one option's text is quoted after it, e.g.
#          "Jibu la mwisho ni 0.0783 k mole/hr." (option text alone, with no answer word, is not used: the
#          responses often end by going through the options)
#   last   no answer word but exactly one letter in the final paragraph, which is not itself an option of a list
#          ("综上所述，最可能的原因是G. ...", "...政治理論（G）です。", "...— вариант J."); "A" or "I" followed by a
#          lowercase word ("A higher price", "I think") is an English word there, not a letter
# else no letter (counts as wrong). Cyrillic and full-width look-alikes of A-J are read as A-J.
CUES = ("answer", "antwort", "respuesta", "réponse", "reponse", "ответ", "jibu", "উত্তর", "సమాధానం", "జవాబు",
        "คำตอบ", "答え", "正解", "答案", "答")
CUE = re.compile("|".join(map(re.escape, CUES)), re.I)
TOKEN = re.compile(r"(?<![A-Za-z])\(?([A-J])\)?(?![A-Za-z'’])")
BOXED = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([A-J])\)?")
LOOKALIKE = str.maketrans("АВСЕНІ" + "ＡＢＣＤＥＦＧＨＩＪ", "ABCEHI" + "ABCDEFGHIJ")


# LaTeX maths ($$...$$, $...$, \[...\], \(...\)), removed before the language judge: its command names and units
# (\times, \frac, \text{J mol}) are Latin words that the judge reads as English lines, so STEM answers heavy in maths
# fail to count as in T (Qwen3-8B, the native question in STEM: 0.83 in T with them, 0.95 without; zh 0.67 -> 0.89)
MATH = re.compile(r"\$\$.*?\$\$|\$[^$\n]*\$|\\\[.*?\\\]|\\\(.*?\\\)", re.S)


def norm(t):
    return " ".join(re.sub(r"[\W_]+", " ", t.lower()).split())


# A box with no letter A-J but a letter of T's script: models steered into T box the option letter in T's script
# (Qwen3-32B, ReCoVeR into ru: 28% of responses). It is read as the Latin letter it transliterates: Cyrillic by ISO 9
# (Г = G, Д = D, Х = H, Й = J), and the letters whose ISO 9 letter is not one of A-J (В v, Ж ž, З z, К k) by their
# place in the alphabet (А Б В Г Д Е Ж З И К = A-J: В = C, Ж = G, З = H, К = J); Bengali and Telugu letters by the
# Latin letter they write (গ ga = G, জ ja = J, হ ha = H, ই i = I; Telugu ఐ, the name of I). Others count as no answer.
# Checked against the gold answers (Qwen3-32B, Gemma-3-12B): each reads about as often right as the Latin boxes.
LOCAL = re.compile(r"\\boxed\{\s*(?:\\text\{)?\s*\(?([^\W\d_A-Za-z][^\W\d_]{0,2})\s*[).]?\s*\}")
TRANSLIT = dict(zip("АБГДЕИЙФХ", "ABGDEIJFH")) | dict(zip("ВЖЗК", "CGHJ")) | dict(zip("গজহই", "GJHI")) | {"ఐ": "I"}


def letter(response, options):
    """(letter or None, how): how is boxed, cue, text, last, multi or None."""
    r = response.translate(LOOKALIKE)
    if m := list(BOXED.finditer(r)):
        return m[-1].group(1), "boxed"
    cues = list(CUE.finditer(r))
    if cues:
        first = TOKEN.search(r[cues[-1].end():][:40])
        if first:
            # what follows the letter on its line: another letter listed right after it ("G, J", "D, E na G")
            rest = re.split(r"[\n。]", r[cues[-1].end() + first.end():], maxsplit=1)[0]
            if re.match(r"\s*([,，、/]|(and|or|und|y|o|et|ou|и|или|na|au|和|或)\s)\s*\(?[A-J]\)?(?![A-Za-z])", rest):
                return None, "multi"
            return first.group(1), "cue"
    if cues:
        t = norm(r[cues[-1].end():])
        hits = [k for k, o in enumerate(options) if len(norm(o)) >= 4 and norm(o) in t]
        hits = [k for k in hits if not any(k != h and norm(options[k]) in norm(options[h]) for h in hits)]
        if len(hits) == 1:
            return LETTERS[hits[0]], "text"
    else:
        last = [b for b in re.split(r"\n\s*\n", r) if b.strip()][-1].strip()
        if not re.match(r"[*\-\s]*\(?[A-J][.):：]", last):
            found = {m.group(1) for m in TOKEN.finditer(last)
                     if not (m.group(1) in "AI" and re.match(r"\s+[a-zà-ÿ]", last[m.end():]))}
            if len(found) == 1:
                return found.pop(), "last"
    return None, None
