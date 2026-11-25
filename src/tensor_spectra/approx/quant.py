"""Uniform affine/symmetric quantize-dequantize simulation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch

from tensor_spectra.approx.low_rank import ApproximationError, _matrix


@dataclass(frozen=True, slots=True)
class QuantizedTensor:
    value: torch.Tensor
    scale_count: int


_QUANTILE_MAX_ELEMENTS = 2**24  # torch.quantile input-size limit


def _row_quantile(blocks: torch.Tensor, q: float) -> torch.Tensor:
    """Per-row quantile, chunked to respect torch.quantile's input-size limit."""
    rows_per_chunk = max(1, _QUANTILE_MAX_ELEMENTS // max(blocks.shape[1], 1))
    return torch.cat(
        [
            torch.quantile(chunk, q, dim=1, keepdim=True)
            for chunk in torch.split(blocks, rows_per_chunk, dim=0)
        ]
    )


def _quantize_blocks(
    blocks: torch.Tensor,
    bits: int,
    scheme: str,
    clip_percentile: float | None,
) -> torch.Tensor:
    """Quantize-dequantize every row of ``blocks`` independently (one scale per row)."""
    if clip_percentile is not None:
        if scheme == "symmetric":
            bound = _row_quantile(blocks.abs(), clip_percentile / 100)
            blocks = blocks.clamp(-bound, bound)
        else:
            tail = (100 - clip_percentile) / 200
            blocks = blocks.clamp(_row_quantile(blocks, tail), _row_quantile(blocks, 1 - tail))
    if scheme == "affine":
        minimum = blocks.amin(dim=1, keepdim=True)
        maximum = blocks.amax(dim=1, keepdim=True)
        scale = (maximum - minimum) / (2**bits - 1)
        degenerate = scale == 0
        safe_scale = torch.where(degenerate, torch.ones_like(scale), scale)
        quantized = ((blocks - minimum) / safe_scale).round().clamp(
            0, 2**bits - 1
        ) * safe_scale + minimum
        return torch.where(degenerate, blocks, quantized)
    if scheme == "symmetric":
        maximum = blocks.abs().amax(dim=1, keepdim=True)
        quantized_max = 2 ** (bits - 1) - 1
        degenerate = maximum == 0
        scale = torch.where(degenerate, torch.ones_like(maximum), maximum / quantized_max)
        quantized = (blocks / scale).round().clamp(-quantized_max, quantized_max) * scale
        return torch.where(degenerate, blocks, quantized)
    raise ApproximationError("quantization scheme must be affine or symmetric")


def quantize_dequantize(
    matrix: torch.Tensor,
    bits: int,
    *,
    scheme: str = "affine",
    granularity: str = "per_tensor",
    group_size: int = 128,
    clip_percentile: float | None = None,
) -> QuantizedTensor:
    """Simulate uniform quantization and return the dequantized matrix."""
    return _quantize_dequantize_validated(
        _matrix(matrix),
        bits,
        scheme=scheme,
        granularity=granularity,
        group_size=group_size,
        clip_percentile=clip_percentile,
    )


def _quantize_dequantize_validated(
    value: torch.Tensor,
    bits: int,
    *,
    scheme: str,
    granularity: str,
    group_size: int,
    clip_percentile: float | None,
) -> QuantizedTensor:
    """``quantize_dequantize`` for a matrix already validated by ``_matrix`` (float64, CPU)."""
    if bits < 2:
        raise ApproximationError("quantization bits must be at least 2")
    if group_size <= 0:
        raise ApproximationError("group_size must be positive")
    if clip_percentile is not None and not 0 < clip_percentile <= 100:
        raise ApproximationError("clip_percentile must be in (0, 100]")
    if scheme not in {"affine", "symmetric"}:
        raise ApproximationError("quantization scheme must be affine or symmetric")
    if bits == 32:
        return QuantizedTensor(value.clone(), 0)
    if granularity == "per_tensor":
        blocks = value.reshape(1, -1)
        return QuantizedTensor(
            _quantize_blocks(blocks, bits, scheme, clip_percentile).reshape_as(value), 1
        )
    if granularity == "per_row":
        return QuantizedTensor(
            _quantize_blocks(value, bits, scheme, clip_percentile), value.shape[0]
        )
    if granularity == "per_col":
        quantized = _quantize_blocks(value.transpose(0, 1), bits, scheme, clip_percentile)
        return QuantizedTensor(quantized.transpose(0, 1).contiguous(), value.shape[1])
    if granularity == "per_group":
        flattened = value.flatten()
        full = (len(flattened) // group_size) * group_size
        parts = []
        if full:
            parts.append(
                _quantize_blocks(
                    flattened[:full].reshape(-1, group_size), bits, scheme, clip_percentile
                ).flatten()
            )
        if full < len(flattened):
            parts.append(
                _quantize_blocks(
                    flattened[full:].reshape(1, -1), bits, scheme, clip_percentile
                ).flatten()
            )
        count = math.ceil(len(flattened) / group_size)
        return QuantizedTensor(torch.cat(parts).reshape_as(value), count)
    raise ApproximationError("granularity must be per_tensor, per_row, per_col, or per_group")


def quantization_curve(
    matrix: torch.Tensor,
    bits: Sequence[int],
    *,
    scheme: str = "affine",
    granularity: str = "per_tensor",
    group_size: int = 128,
    clip_percentile: float | None = None,
) -> dict[str, Any]:
    """Compute reconstruction error, MSE, and SQNR across bit widths."""
    value = _matrix(matrix)
    widths = sorted(set(bits))
    norm_squared = value.square().sum()
    norm = torch.sqrt(norm_squared)
    errors: list[float] = []
    mean_squared_errors: list[float] = []
    sqnr: list[float] = []
    scale_counts: list[int] = []
    for width in widths:
        quantized = _quantize_dequantize_validated(
            value,
            width,
            scheme=scheme,
            granularity=granularity,
            group_size=group_size,
            clip_percentile=clip_percentile,
        )
        residual_squared = (value - quantized.value).square().sum()
        residual_norm = torch.sqrt(residual_squared)
        relative = float((residual_norm / norm).item()) if norm > 0 else 0.0
        mse = float((residual_squared / value.numel()).item())
        ratio = (
            float((norm_squared / residual_squared).item()) if residual_squared > 0 else math.inf
        )
        errors.append(relative)
        mean_squared_errors.append(mse)
        sqnr.append(10 * math.log10(ratio) if math.isfinite(ratio) else math.inf)
        scale_counts.append(quantized.scale_count)
    return {
        "bits": widths,
        "scheme": scheme,
        "granularity": granularity,
        "group_size": group_size if granularity == "per_group" else None,
        "clip_percentile": clip_percentile,
        "frobenius_error": errors,
        "mse": mean_squared_errors,
        "sqnr_db": sqnr,
        "scale_count": scale_counts,
    }
