"""Architecture-normalized model introspection."""

from __future__ import annotations

from typing import Any, TypedDict

import torch
from torch import nn
from transformers import PreTrainedModel


class ArchitectureMetadata(TypedDict):
    n_layers: int
    n_heads: int
    n_kv_heads: int
    d_head: int
    d_ff: int
    hidden_size: int
    rope: bool
    gqa_factor: int


class ModelIntrospectionError(ValueError):
    """Raised when required architecture metadata cannot be determined."""


def _text_config(model: PreTrainedModel) -> Any:
    config = model.config
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        return get_text_config()
    return getattr(config, "text_config", config)


def _positive_int(config: Any, names: tuple[str, ...], label: str) -> int:
    for name in names:
        value = getattr(config, name, None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            return value
    aliases = ", ".join(names)
    raise ModelIntrospectionError(f"cannot determine {label}; expected one of: {aliases}")


def _uses_rope(model: PreTrainedModel, config: Any) -> bool:
    if getattr(config, "rope_theta", None) is not None:
        return True
    if getattr(config, "rope_scaling", None) is not None:
        return True
    if getattr(config, "position_embedding_type", None) == "rotary":
        return True
    return any("rotary" in type(module).__name__.lower() for module in model.modules())


def describe(model: PreTrainedModel) -> ArchitectureMetadata:
    """Return a target-independent description of a causal LM architecture."""
    config = _text_config(model)
    n_layers = _positive_int(
        config,
        ("num_hidden_layers", "n_layer", "num_layers"),
        "number of hidden layers",
    )
    n_heads = _positive_int(
        config,
        ("num_attention_heads", "n_head", "num_heads"),
        "number of attention heads",
    )
    hidden_size = _positive_int(
        config,
        ("hidden_size", "n_embd", "d_model"),
        "hidden size",
    )

    if getattr(config, "multi_query", False):
        n_kv_heads = 1
    else:
        try:
            n_kv_heads = _positive_int(
                config,
                ("num_key_value_heads", "n_head_kv", "num_kv_heads"),
                "number of key/value heads",
            )
        except ModelIntrospectionError:
            n_kv_heads = n_heads

    head_dim = getattr(config, "head_dim", None)
    if not isinstance(head_dim, int) or isinstance(head_dim, bool) or head_dim <= 0:
        if hidden_size % n_heads:
            raise ModelIntrospectionError(
                f"hidden_size ({hidden_size}) is not divisible by n_heads ({n_heads})"
            )
        head_dim = hidden_size // n_heads

    try:
        d_ff = _positive_int(
            config,
            ("intermediate_size", "n_inner", "ffn_dim", "d_ff"),
            "feed-forward dimension",
        )
    except ModelIntrospectionError:
        # GPT-style configs use n_inner=None to mean four times the hidden size.
        d_ff = 4 * hidden_size

    if n_heads % n_kv_heads:
        raise ModelIntrospectionError(
            f"n_heads ({n_heads}) is not divisible by n_kv_heads ({n_kv_heads})"
        )

    return {
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "d_head": head_dim,
        "d_ff": d_ff,
        "hidden_size": hidden_size,
        "rope": _uses_rope(model, config),
        "gqa_factor": n_heads // n_kv_heads,
    }


def first_model_device(model: nn.Module) -> str:
    """Return the device of the first parameter, for diagnostics and tests."""
    try:
        return str(next(model.parameters()).device)
    except StopIteration:
        return "cpu"


def input_device(model: nn.Module) -> torch.device:
    """Return the device on which the model expects token IDs."""
    get_embeddings = getattr(model, "get_input_embeddings", None)
    if callable(get_embeddings):
        embeddings = get_embeddings()
        weight = getattr(embeddings, "weight", None)
        if isinstance(weight, torch.Tensor) and weight.device.type != "meta":
            return weight.device
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")
