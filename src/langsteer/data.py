"""Download the raw data, pinned to the revisions the paper used, into data/raw_data/<name>/.

  mgsm          MGSM (Shi et al., 2023), the 11 languages                            Hugging Face juletxara/mgsm
  mmlu_prox     MMLU-ProX (Xuan et al., 2025), the 11 MGSM languages of its 29         Hugging Face li-lab/MMLU-ProX
  lcb           the Language Confusion Benchmark test sets (Marchisio et al., 2024)  GitHub for-ai/language-confusion
  lcb_words     its English word list                                                 GitHub for-ai/language-confusion
  flores        FLORES-200 (NLLB Team, 2022), for the language vectors                dl.fbaipublicfiles.com
  fasttext_bin  the fastText language identifier lid.176.bin (Joulin et al., 2016)    dl.fbaipublicfiles.com
  wikipedia     the first shard of Wikipedia 20231101 in 14 languages (LAPE neurons)  Hugging Face wikimedia/wikipedia

Usage: python -m langsteer.data [name ...]   (default: all but wikipedia, which only the LAPE baseline needs, ~4 GB)
"""
import hashlib
import sys
import urllib.request

from huggingface_hub import snapshot_download

from langsteer.paths import RAW

LANGS = "en bn de es fr ja ru sw te th zh".split()
HUB = {  # name -> (dataset, revision, files)
    "mgsm": ("juletxara/mgsm", "b2f13d426afe3be8d69a7e739b36724db8b66bbc", ["*/*.parquet", "README.md"]),
    "mmlu_prox": ("li-lab/MMLU-ProX", "8e6106a6c6ce1c5027e66cc338143cf997b2aa09",
                  [f"{l}/*.parquet" for l in LANGS] + ["README.md"]),
}
LCB = "https://raw.githubusercontent.com/for-ai/language-confusion/0cfdbb4a64502648938c456b2fa9689968f22298"
FILES = {  # name -> (url, file name, SHA-256 or None for a pinned commit)
    "lcb": (f"{LCB}/test_sets.zip", "test_sets.zip", None),
    "lcb_words": (f"{LCB}/words", "words", None),
    "flores": ("https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz", "flores200_dataset.tar.gz",
               "b8b0b76783024b85797e5cc75064eb83fc5288b41e9654dabc7be6ae944011f6"),
    "fasttext_bin": ("https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin", "lid.176.bin",
                     "7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e"),
}
ALL = [*HUB, *FILES, "wikipedia"]


def main():
    names = sys.argv[1:] or [n for n in ALL if n != "wikipedia"]
    if unknown := set(names) - set(ALL):
        sys.exit(f"unknown source(s): {sorted(unknown)}; choose from {ALL}")
    for name in names:
        if name in HUB:
            repo, rev, patterns = HUB[name]
            snapshot_download(repo_id=repo, repo_type="dataset", revision=rev, allow_patterns=patterns,
                              local_dir=RAW / name)
        elif name in FILES:
            url, fname, sha256 = FILES[name]
            out = RAW / name / fname
            out.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, out)
            if sha256 and hashlib.sha256(out.read_bytes()).hexdigest() != sha256:
                sys.exit(f"{name}: SHA-256 mismatch for {url}")
        else:
            from lape.identify import download
            download()
        print(f"{name} -> {(RAW / name).relative_to(RAW.parents[1])}")


if __name__ == "__main__":
    main()
