"""MGSM (Shi et al., 2023): the 250 test items in 11 languages, the dev/test split and the answer parser.

The rows are read from the raw parquet files (python -m pols.data mgsm): {"id": "mgsm-0000", "answer": 18,
"text": {lang: {"question": ...}}}, parallel by index in every language. split() sorts them by crc32(id); the first
N_DEV are dev, the other 200 test, the same items in every language.
"""
import re
import zlib

import pandas as pd

from pols.languages import LANGS
from pols.paths import RAW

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
