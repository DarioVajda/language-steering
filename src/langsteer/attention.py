"""Attention for fast batched decoding: "sdpa_gqa_decode", registered with transformers on import.

Decode steps attend with the grouped query heads folded into the query axis instead of copying the KV cache to every
query head (repeat_kv, which transformers' sdpa does whenever there is a padding mask). Outputs are unchanged up to
bf16 rounding (the same size as from changing the batch). Prompt passes use sdpa unchanged.
"""
import torch
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask


def sdpa_gqa_decode(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
    """sdpa, except that a single-token (decode) query attends to the grouped KV heads directly:
    query heads kv*g .. kv*g+g-1 of KV head kv become g query positions, so the cache is not repeated."""
    B, H, q, d = query.shape
    Hkv = key.shape[1]
    if q != 1 or H == Hkv:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                                      is_causal=is_causal, **kwargs)
    mask = attention_mask[:, :, :, :key.shape[2]] if attention_mask is not None else None   # [B, 1, 1, T]
    out = torch.nn.functional.scaled_dot_product_attention(query.reshape(B, Hkv, H // Hkv, d), key, value,
                                                           attn_mask=mask, scale=scaling)
    return out.reshape(B, H, 1, d).transpose(1, 2).contiguous(), None


AttentionInterface.register("sdpa_gqa_decode", sdpa_gqa_decode)
AttentionMaskInterface.register("sdpa_gqa_decode", sdpa_mask)   # the masks of "sdpa"
