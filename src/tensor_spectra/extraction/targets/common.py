"""Small architecture adapters shared by built-in hook and weight targets."""

from __future__ import annotations

import inspect
import math
import sys
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch import nn
from transformers import PreTrainedModel

from tensor_spectra.extraction.records import AttentionSpec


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


# Per-projection normalizations some attention modules apply before RoPE (Qwen3, OLMo2, Gemma3,
# Cohere, Persimmon, ...). Hooks that recompute a projection must apply them too.
QK_NORM_NAMES: dict[str, tuple[str, ...]] = {
    "q": ("q_norm", "q_layernorm", "query_layernorm"),
    "k": ("k_norm", "k_layernorm", "key_layernorm"),
    "v": ("v_norm", "v_layernorm", "value_layernorm"),
}
_KNOWN_NORM_NAMES = {name for names in QK_NORM_NAMES.values() for name in names}


def projection_norm(attention: nn.Module, kind: str) -> nn.Module | None:
    """The normalization ``attention`` applies to its ``kind`` ('q', 'k', 'v') projection."""
    for name in QK_NORM_NAMES[kind]:
        module = getattr(attention, name, None)
        if isinstance(module, nn.Module):
            return module
    return None


def _norm_scope(norm: nn.Module, n_heads: int, d_head: int) -> str | None:
    """Whether ``norm`` acts on each head (``'head'``) or on the whole projection.

    Read from the normalization weight: ``[d_head]`` or ``[n_heads, d_head]`` means per head
    (applied after splitting the heads), ``[n_heads * d_head]`` means the whole projection
    (applied before). A weightless normalization is ambiguous and returns ``None``.
    """
    weight = getattr(norm, "weight", None)
    if not isinstance(weight, torch.Tensor):
        return None
    shape = tuple(weight.shape)
    if shape in {(d_head,), (n_heads, d_head)}:
        return "head"
    if shape == (n_heads * d_head,):
        return "projection"
    return None


def projection_norm_issue(attention: nn.Module, heads: dict[str, int], d_head: int) -> str | None:
    """Why the projection normalizations of ``attention`` cannot be reproduced, if they cannot.

    ``heads`` maps each projection kind the hook recomputes to its head count. Unknown
    normalization children are refused rather than silently skipped: a recomputed projection
    that misses one would not be the tensor the model attends with.
    """
    for name, _ in attention.named_children():
        if "norm" in name.lower() and name not in _KNOWN_NORM_NAMES:
            return f"attention module has an unrecognized normalization '{name}'"
    for kind, n_heads in heads.items():
        norm = projection_norm(attention, kind)
        if norm is not None and _norm_scope(norm, n_heads, d_head) is None:
            return (
                f"cannot tell whether the {kind} projection normalization acts per head or on "
                "the whole projection"
            )
    return None


def project_heads(
    attention: nn.Module,
    kind: str,
    hidden_states: torch.Tensor,
    n_heads: int,
    d_head: int,
    *,
    apply_norm: bool = True,
) -> torch.Tensor:
    """Recompute one attention projection as ``[batch, heads, tokens, d_head]`` before RoPE.

    With ``apply_norm`` the module's projection normalization (e.g. Qwen3 ``k_norm``) is
    applied where the model applies it, so the result is the tensor RoPE receives.
    """
    projected = getattr(attention, f"{kind}_proj")(hidden_states)
    norm = projection_norm(attention, kind) if apply_norm else None
    scope = _norm_scope(norm, n_heads, d_head) if norm is not None else None
    if norm is not None and scope is None:
        raise ValueError(f"cannot reproduce the {kind} projection normalization")
    if scope == "projection":
        projected = norm(projected)  # type: ignore[misc]
    heads = projected.view(hidden_states.shape[0], hidden_states.shape[1], n_heads, d_head)
    if scope == "head":
        heads = norm(heads)  # type: ignore[misc]
    return heads.transpose(1, 2)


def projection_biases(
    attention: nn.Module, kind: str, n_heads: int, d_head: int, *, apply_norm: bool = True
) -> list[torch.Tensor] | None:
    """Per-head bias of the ``kind`` projection as float32 CPU vectors, when it is an offset.

    ``None`` when the projection has no bias, or when a normalization applied after it
    (``apply_norm``) makes the bias no longer a constant added to every token.
    """
    bias = getattr(getattr(attention, f"{kind}_proj", None), "bias", None)
    if not isinstance(bias, torch.Tensor):
        return None
    if apply_norm and projection_norm(attention, kind) is not None:
        return None
    value = bias.detach().to(device="cpu", dtype=torch.float32)
    if value.shape != (n_heads * d_head,):
        return None
    return list(value.view(n_heads, d_head).unbind(0))


def hook_point_name(rope: str) -> str:
    """Record ``hook_point`` of a recomputed attention projection."""
    return f"self_attn.{rope}_rope"


def qk_norm_applied(model: PreTrainedModel, kind: str, qk_norm: str) -> bool | None:
    """``flags.qk_norm_applied`` of a ``kind`` ('q', 'k', 'v') projection capture.

    ``None`` when the model does not normalize that projection, else whether ``qk_norm``
    kept the normalization (``past_key_values`` captures always carry it).
    """
    layers = decoder_layers(model) or []
    attention = attention_module(layers[0]) if layers else None
    if attention is None or projection_norm(attention, kind) is None:
        return None
    return qk_norm == "apply"


def rotate_half(value: torch.Tensor) -> torch.Tensor:
    first, second = value.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


Rotary = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def _modeling_rotary(attention: nn.Module) -> tuple[bool, Rotary | None]:
    """The ``apply_rotary_pos_emb`` of the module's own modeling file, adapted to one tensor.

    Returns ``(defined, rotary)``: ``defined`` tells whether the file defines the function,
    ``rotary`` is ``None`` when its signature is not one of the two common forms.
    """
    module = sys.modules.get(type(attention).__module__)
    function = getattr(module, "apply_rotary_pos_emb", None)
    if not callable(function):
        return False, None
    try:
        names = list(inspect.signature(function).parameters)
    except (TypeError, ValueError):
        return True, None
    if names[:4] == ["q", "k", "cos", "sin"]:
        return True, lambda value, cos, sin: function(value, value, cos, sin)[0]
    if names[:3] == ["x", "cos", "sin"]:
        return True, lambda value, cos, sin: function(value, cos, sin)
    return True, None


def rotation_needed(rope: str, config: Any) -> bool:
    """Whether a capture must reproduce the model's RoPE: post-RoPE projections, or pre-RoPE
    ones that attention-aware errors (``key_space: pre``) or ``analysis.rope_comparison``
    rotate."""
    aware = config.approximation.attention_aware
    return (
        rope == "post"
        or (aware.enabled and aware.key_space == "pre")
        or bool(config.analysis.rope_comparison)
    )


def rotary_issue(attention: nn.Module) -> str | None:
    """Why post-RoPE projections of ``attention`` cannot be recomputed, if they cannot."""
    defined, rotary = _modeling_rotary(attention)
    if defined and rotary is None:
        return "the model's apply_rotary_pos_emb has an unrecognized signature"
    return None


def apply_rotary(
    value: torch.Tensor, position_embeddings: Any, attention: nn.Module | None = None
) -> torch.Tensor:
    """Rotate ``[batch, heads, tokens, d_head]`` projections as ``attention`` does.

    The rotation of the attention module's own modeling file is used when it defines one
    (e.g. the interleaved RoPE of Cohere); otherwise the Llama convention (``rotate_half`` on
    the two halves of the head dimension). When ``cos`` is narrower than the head (partial
    rotary: Phi, StableLM, GLM), only the leading ``cos.shape[-1]`` channels are rotated, as
    the Hugging Face implementations do.
    """
    if not isinstance(position_embeddings, (tuple, list)) or len(position_embeddings) != 2:
        raise ValueError("attention hook did not receive rotary cos/sin position embeddings")
    cos, sin = position_embeddings
    if not isinstance(cos, torch.Tensor) or not isinstance(sin, torch.Tensor):
        raise ValueError("rotary position embeddings must be tensors")
    rotary_dim = cos.shape[-1]
    if rotary_dim < value.shape[-1]:
        rotated = apply_rotary(value[..., :rotary_dim], (cos, sin), attention)
        return torch.cat((rotated, value[..., rotary_dim:]), dim=-1)
    if attention is not None:
        defined, rotary = _modeling_rotary(attention)
        if rotary is not None:
            return rotary(value, cos, sin)
        if defined:
            raise ValueError(rotary_issue(attention))
    if cos.ndim == value.ndim - 2:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    while cos.ndim < value.ndim:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    return value * cos + rotate_half(value) * sin


def rotation_for(
    attention: nn.Module, position_embeddings: Any
) -> Callable[[torch.Tensor], torch.Tensor] | None:
    """The RoPE ``attention`` applies in this forward, as a map of ``[tokens, d_head]`` matrices.

    Built from the forward's ``(cos, sin)`` and the model's own rotation (see
    :func:`apply_rotary`); the matrix keeps its dtype and device. ``None`` without rotary
    embeddings.
    """
    if not isinstance(position_embeddings, (tuple, list)) or len(position_embeddings) != 2:
        return None
    if not all(isinstance(item, torch.Tensor) for item in position_embeddings):
        return None
    if rotary_issue(attention) is not None:
        return None
    cos, sin = (item.detach() for item in position_embeddings)

    def rotate(matrix: torch.Tensor) -> torch.Tensor:
        # Device first: MPS cannot cast to float64, so a float64 CPU matrix needs the angles
        # moved off the accelerator before the cast.
        angles = (
            cos.to(device=matrix.device).to(dtype=matrix.dtype),
            sin.to(device=matrix.device).to(dtype=matrix.dtype),
        )
        return apply_rotary(matrix.unsqueeze(0).unsqueeze(0), angles, attention)[0, 0]

    return rotate


def _positive_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) and value > 0 else None


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def _text_config(model: PreTrainedModel) -> Any:
    config = model.config
    get_text_config = getattr(config, "get_text_config", None)
    return get_text_config() if callable(get_text_config) else config


def attention_spec(model: PreTrainedModel, layer_index: int, attention: nn.Module) -> AttentionSpec:
    """How decoder layer ``layer_index`` computes its attention probabilities.

    Read from the attention module where Hugging Face stores it (``scaling``, e.g.
    ``query_pre_attn_scalar**-0.5`` for Gemma 2/3; ``sliding_window``, ``None`` on full-attention
    layers; ``attn_logit_softcapping``), falling back to the model configuration
    (``layer_types``, ``sliding_window``, ``attn_logit_softcapping``) for models that read them
    in their forward (Mistral, Mixtral, Phi-3, Starcoder2).
    """
    config = _text_config(model)
    layer_types = getattr(config, "layer_types", None)
    layer_type = (
        layer_types[layer_index]
        if isinstance(layer_types, (list, tuple)) and layer_index < len(layer_types)
        else None
    )
    if hasattr(attention, "sliding_window"):
        window = _positive_int(attention.sliding_window)
    elif layer_type is not None:
        window = (
            _positive_int(getattr(config, "sliding_window", None))
            if layer_type == "sliding_attention"
            else None
        )
    elif getattr(config, "use_sliding_window", True) is False:
        window = None
    else:
        window = _positive_int(getattr(config, "sliding_window", None))
    softcap = _positive_number(
        attention.attn_logit_softcapping
        if hasattr(attention, "attn_logit_softcapping")
        else getattr(config, "attn_logit_softcapping", None)
    )
    unsupported = None
    if getattr(attention, "is_causal", True) is False:
        unsupported = "bidirectional attention"
    elif isinstance(getattr(attention, "sinks", None), torch.Tensor):
        unsupported = "attention sinks (a learned logit per head added to the softmax)"
    elif layer_type not in {None, "full_attention", "sliding_attention"}:
        unsupported = f"'{layer_type}' layers"
    return AttentionSpec(
        scaling=_positive_number(getattr(attention, "scaling", None)),
        sliding_window=window,
        softcap=softcap,
        unsupported=unsupported,
    )


def attention_specs(model: PreTrainedModel) -> dict[int, AttentionSpec] | None:
    """:func:`attention_spec` of every decoder layer, or ``None`` when one cannot be located."""
    layers = decoder_layers(model)
    if layers is None:
        return None
    specs: dict[int, AttentionSpec] = {}
    for index, layer in enumerate(layers):
        attention = attention_module(layer)
        if attention is None:
            return None
        specs[index] = attention_spec(model, index, attention)
    return specs
