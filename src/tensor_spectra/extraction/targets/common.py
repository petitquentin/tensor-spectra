"""Small architecture adapters shared by built-in hook and weight targets."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
from transformers import PreTrainedModel


def decoder_layers(model: PreTrainedModel) -> Sequence[nn.Module] | None:
    """Locate the ordered decoder block sequence used by common causal LMs."""
    candidates: tuple[tuple[str, ...], ...] = (
        ("model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("model", "decoder", "layers"),
    )
    for path in candidates:
        value: Any = model
        for name in path:
            value = getattr(value, name, None)
            if value is None:
                break
        if isinstance(value, (nn.ModuleList, list, tuple)) and value:
            return value
    return None


def attention_module(layer: nn.Module) -> nn.Module | None:
    for name in ("self_attn", "attention", "attn"):
        module = getattr(layer, name, None)
        if isinstance(module, nn.Module):
            return module
    return None


def mlp_module(layer: nn.Module) -> nn.Module | None:
    for name in ("mlp", "feed_forward", "ffn"):
        module = getattr(layer, name, None)
        if isinstance(module, nn.Module):
            return module
    return None


def dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def detached_fp32(matrix: torch.Tensor) -> torch.Tensor:
    return matrix.detach().to(dtype=torch.float32).contiguous()


def rotate_half(value: torch.Tensor) -> torch.Tensor:
    first, second = value.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rotary(value: torch.Tensor, position_embeddings: Any) -> torch.Tensor:
    if not isinstance(position_embeddings, (tuple, list)) or len(position_embeddings) != 2:
        raise ValueError("attention hook did not receive rotary cos/sin position embeddings")
    cos, sin = position_embeddings
    if not isinstance(cos, torch.Tensor) or not isinstance(sin, torch.Tensor):
        raise ValueError("rotary position embeddings must be tensors")
    if cos.ndim == value.ndim - 2:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    while cos.ndim < value.ndim:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return value * cos + rotate_half(value) * sin
