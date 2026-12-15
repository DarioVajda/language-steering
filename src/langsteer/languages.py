"""The 11 MGSM languages: names, FLORES-200 sentences, and the prompt texts written in each language.

INSTRUCTION[S][T] is "Answer in <T>." written in S (the default instruction), ENGLISH[T] the English one, TARGET[T]
the one written in T, and COT[L] "Let's think step by step." in L (the forced start of a prefilled answer).
"""
import io
import tarfile

from langsteer.paths import RAW

FLORES = RAW / "flores/flores200_dataset.tar.gz"
FLORES_CODE = {"en": "eng_Latn", "bn": "ben_Beng", "de": "deu_Latn", "es": "spa_Latn", "fr": "fra_Latn",
               "ja": "jpn_Jpan", "ru": "rus_Cyrl", "sw": "swh_Latn", "te": "tel_Telu", "th": "tha_Thai",
               "zh": "zho_Hans", "hi": "hin_Deva", "tr": "tur_Latn", "ar": "arb_Arab"}  # the last three: LCB
NAMES = {"bn": "Bengali", "de": "German", "es": "Spanish", "fr": "French", "ja": "Japanese", "ru": "Russian",
         "sw": "Swahili", "te": "Telugu", "th": "Thai", "zh": "Chinese"}
LANGS = ("en",) + tuple(NAMES)  # English first, then the 10 others


def flores(lang):
    with tarfile.open(FLORES) as t:
        f = t.extractfile(f"./flores200_dataset/dev/{FLORES_CODE[lang]}.dev")
        return [l.rstrip("\n") for l in io.TextIOWrapper(f, encoding="utf-8")]



# The name of language T written in language S: CLDR 47 (cldr-localenames-full, languages.json of S).
# Russian needs the prepositional case after "на" ("на немецком языке"); суахили and телугу do not decline.
NAME_IN = {
    "en": {"en": "English", **NAMES},
    "bn": {"en": "ইংরেজি", "de": "জার্মান", "es": "স্প্যানিশ", "fr": "ফরাসি", "ja": "জাপানি", "ru": "রুশ",
           "sw": "সোয়াহিলি", "te": "তেলুগু", "th": "থাই", "zh": "চীনা"},
    "de": {"en": "Englisch", "bn": "Bengalisch", "es": "Spanisch", "fr": "Französisch", "ja": "Japanisch",
           "ru": "Russisch", "sw": "Suaheli", "te": "Telugu", "th": "Thailändisch", "zh": "Chinesisch"},
    "es": {"en": "inglés", "bn": "bengalí", "de": "alemán", "fr": "francés", "ja": "japonés", "ru": "ruso",
           "sw": "suajili", "te": "telugu", "th": "tailandés", "zh": "chino"},
    "fr": {"en": "anglais", "bn": "bengali", "de": "allemand", "es": "espagnol", "ja": "japonais", "ru": "russe",
           "sw": "swahili", "te": "télougou", "th": "thaï", "zh": "chinois"},
    "ja": {"en": "英語", "bn": "ベンガル語", "de": "ドイツ語", "es": "スペイン語", "fr": "フランス語", "ru": "ロシア語",
           "sw": "スワヒリ語", "te": "テルグ語", "th": "タイ語", "zh": "中国語"},
    "ru": {"en": "английском языке", "bn": "бенгальском языке", "de": "немецком языке", "es": "испанском языке",
           "fr": "французском языке", "ja": "японском языке", "sw": "языке суахили", "te": "языке телугу",
           "th": "тайском языке", "zh": "китайском языке"},
    "sw": {"en": "Kiingereza", "bn": "Kibengali", "de": "Kijerumani", "es": "Kihispania", "fr": "Kifaransa",
           "ja": "Kijapani", "ru": "Kirusi", "te": "Kitelugu", "th": "Kithai", "zh": "Kichina"},
    "te": {"en": "ఇంగ్లీష్", "bn": "బంగ్లా", "de": "జర్మన్", "es": "స్పానిష్", "fr": "ఫ్రెంచ్", "ja": "జపనీస్",
           "ru": "రష్యన్", "sw": "స్వాహిలి", "th": "థాయ్", "zh": "చైనీస్"},
    "th": {"en": "อังกฤษ", "bn": "บังกลา", "de": "เยอรมัน", "es": "สเปน", "fr": "ฝรั่งเศส", "ja": "ญี่ปุ่น",
           "ru": "รัสเซีย", "sw": "สวาฮีลี", "te": "เตลูกู", "zh": "จีน"},
    "zh": {"en": "英语", "bn": "孟加拉语", "de": "德语", "es": "西班牙语", "fr": "法语", "ja": "日语", "ru": "俄语",
           "sw": "斯瓦希里语", "te": "泰卢固语", "th": "泰语"},
}
# "Answer in <T>." in S (imperative).
TEMPLATE = {"en": "Answer in {}.", "bn": "{} ভাষায় উত্তর দিন।", "de": "Antworte auf {}.", "es": "Responde en {}.",
            "fr": "Réponds en {}.", "ja": "{}で答えてください。", "ru": "Отвечай на {}.", "sw": "Jibu kwa {}.",
            "te": "{} భాషలో సమాధానం ఇవ్వండి.", "th": "ตอบเป็นภาษา{}", "zh": "请用{}回答。"}
INSTRUCTION = {s: {t: TEMPLATE[s].format(n) for t, n in NAME_IN[s].items() if t != s} for s in LANGS}
ENGLISH = {t: TEMPLATE["en"].format(n) for t, n in NAME_IN["en"].items()}  # "Answer in <T>." for every T
# Each language's name for itself, as the templates take it: "Answer in <T>." written in T.
SELF_NAME = {"en": "English", "bn": "বাংলা", "de": "Deutsch", "es": "español", "fr": "français", "ja": "日本語",
             "ru": "русском языке", "sw": "Kiswahili", "te": "తెలుగు", "th": "ไทย", "zh": "中文"}
TARGET = {t: TEMPLATE[t].format(n) for t, n in SELF_NAME.items()}
# "Let's think step by step." as in MMLU-ProX's validation cot_content (checked by langsteer.mmlu_prox.check_cot):
# the end of the MMLU-ProX prompt in S, and the forced start of the answer in T of instruction_prefill.
COT = {"en": "Let's think step by step.", "bn": "আসুন ধাপে ধাপে চিন্তা করি।", "de": "Denken wir Schritt für Schritt nach.",
       "es": "Pensemos paso a paso.", "fr": "Réfléchissons étape par étape.", "ja": "一歩一歩考えていきましょう。",
       "ru": "Давайте подумаем шаг за шагом.", "sw": "Hebu tufikiria hatua kwa hatua.", "te": "దశలవారీగా ఆలోచిద్దాం.",
       "th": "มาคิดทีละขั้นตอนกัน", "zh": "让我们一步一步地思考。"}
