"""POLS: prompt-only language steering for cross-lingual answers (see pols.steering).

The library: model (generation with steering hooks), steering (POLS and the language vectors), languages (names,
FLORES-200, the instructions in every language), mgsm (data, split, parser), judge (correct and in the target
language), stats (paired tests), lape (the LAPE baseline's neurons) and data (the downloads).
"""


def __getattr__(name):  # `from pols import POLS` without importing torch for the CPU-only modules
    if name in ("POLS", "SETTINGS", "language_means"):
        from pols import steering
        return getattr(steering, name)
    raise AttributeError(name)
