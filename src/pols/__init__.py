"""POLS: prompt-only language steering for cross-lingual answers.

  steering  the POLS class (a model with its chosen setting) and the settings of the paper
  vectors   the language vectors, from the mean hidden states of FLORES-200 sentences
  hooks     the steering itself, an intervention of langsteer.model.Model.generate
"""


def __getattr__(name):  # `from pols import POLS` without importing torch for the CPU-only modules
    if name in ("POLS", "SETTINGS"):
        from pols import steering
        return getattr(steering, name)
    raise AttributeError(name)
