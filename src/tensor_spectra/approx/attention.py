"""Attention probabilities as the model computes them: scaling, soft-capping, causal and
sliding-window masks (:class:`~tensor_spectra.extraction.AttentionSpec`)."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import torch

from tensor_spectra.extraction import AttentionSpec


class UnsupportedAttentionError(ValueError):
    """Raised when a layer's attention has a feature that is not reproduced."""


def unsupported_attention(
    specs: Mapping[int, AttentionSpec] | None, layers: Iterable[int]
) -> str | None:
    """Why the attention of one of ``layers`` cannot be recomputed faithfully, or ``None``.

    Analyses that recompute attention (attention outputs, value whitening) are skipped with
    this reason rather than reporting another attention's errors.
    """
    for layer in sorted(set(layers)):
        spec = (specs or {}).get(layer)
        if spec is not None and spec.unsupported is not None:
            return (
                f"layer {layer} uses {spec.unsupported}, which attention recomputation does "
                "not model"
            )
    return None


def check_supported(spec: AttentionSpec | None, layer: int) -> None:
    """Refuse a layer whose attention cannot be recomputed faithfully."""
    reason = unsupported_attention({layer: spec} if spec is not None else None, [layer])
    if reason is not None:
        raise UnsupportedAttentionError(
            f"{reason}: attention-aware errors and value whitening would not match the model"
        )


def attention_logits(
    queries: torch.Tensor, keys: torch.Tensor, spec: AttentionSpec | None = None
) -> torch.Tensor:
    """Scaled and soft-capped logits ``queries @ keys^T`` before masking (batched over keys).

    The default scaling divides by ``sqrt(d_head)``, as before model-specific scalings were
    read, so plain models keep bit-identical results.
    """
    logits = queries @ keys.transpose(-1, -2)
    d_head = queries.shape[-1]
    if (
        spec is None
        or spec.scaling is None
        or math.isclose(spec.scaling, d_head**-0.5, rel_tol=1e-9)
    ):
        logits = logits / math.sqrt(d_head)
    else:
        logits = logits * spec.scaling
    if spec is not None and spec.softcap is not None:
        logits = torch.tanh(logits / spec.softcap) * spec.softcap
    return logits


def first_visible_key(query_start: int, spec: AttentionSpec | None) -> int:
    """Index of the first key any query from ``query_start`` on can see."""
    window = spec.sliding_window if spec is not None else None
    return 0 if window is None else max(0, query_start - window + 1)


def mask_outside_window_(
    logits: torch.Tensor, query_start: int, key_start: int, spec: AttentionSpec | None
) -> torch.Tensor:
    """Set to ``-inf`` the logits of keys ``j <= i - W`` (sliding window ``W``), in place.

    ``logits[..., a, b]`` is query ``query_start + a`` against key ``key_start + b``. Without a
    window, or when the window covers every pair, ``logits`` is left untouched.
    """
    window = spec.sliding_window if spec is not None else None
    query_count, key_count = logits.shape[-2:]
    if window is None or query_start + query_count - 1 - window < key_start:
        return logits
    rows = torch.arange(query_start, query_start + query_count, device=logits.device)
    columns = torch.arange(key_start, key_start + key_count, device=logits.device)
    return logits.masked_fill_(columns[None, :] <= rows[:, None] - window, -torch.inf)


def attention_probabilities(
    queries: torch.Tensor, keys: torch.Tensor, spec: AttentionSpec | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(logits, probabilities)`` ``[T, T]`` of one head: causal (and windowed) softmax."""
    logits = attention_logits(queries, keys, spec)
    causal = torch.triu(torch.ones_like(logits, dtype=torch.bool), diagonal=1)
    masked = mask_outside_window_(logits.masked_fill(causal, -torch.inf), 0, 0, spec)
    return logits, torch.softmax(masked, dim=-1)
