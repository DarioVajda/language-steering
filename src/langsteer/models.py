"""The models of the paper, and the one a study runs on.

Each entry: the Hugging Face id, the end-of-turn token of its chat template, and the steering-layer grid (1-indexed
blocks, about 25-75% of the depth) searched on dev. Gemma 3 interleaves 5 sliding-window (1024-token) attention
blocks with one full-attention block; its grid is the full-attention blocks in 25-75% of its depth.

A study runs on the model named by the environment variable LANGSTEER_MODEL, which langsteer.run sets (--models).
"""
import os
import sys

MODELS = {"llama-3.1-8b": dict(hf="meta-llama/Llama-3.1-8B-Instruct", eot="<|eot_id|>", layers=(8, 12, 16, 20, 24)),
          "qwen3-8b": dict(hf="Qwen/Qwen3-8B", eot="<|im_end|>", layers=(8, 12, 16, 20, 24, 28)),
          "qwen3-32b": dict(hf="Qwen/Qwen3-32B", eot="<|im_end|>", layers=(16, 24, 32, 40, 48)),
          "gemma3-12b": dict(hf="google/gemma-3-12b-it", eot="<end_of_turn>", layers=(12, 18, 24, 30, 36))}


def selected():
    """The model a study runs on (LANGSTEER_MODEL); exits with a message if it is not set to one of MODELS."""
    name = os.environ.get("LANGSTEER_MODEL")
    if name not in MODELS:
        sys.exit(f"choose the model: python -m langsteer.run --models <{'|'.join(MODELS)}> ... "
                 f"(or set LANGSTEER_MODEL)")
    return name
