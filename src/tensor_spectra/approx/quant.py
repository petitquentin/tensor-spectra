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


def _quantize_block(
    block: torch.Tensor,
    bits: int,
    scheme: str,
    clip_percentile: float | None,
) -> torch.Tensor:
    if clip_percentile is not None:
        if scheme == "symmetric":
            bound = torch.quantile(block.abs(), clip_percentile / 100)
            block = block.clamp(-bound, bound)
        else:
            tail = (100 - clip_percentile) / 200
            lower = torch.quantile(block, tail)
            upper = torch.quantile(block, 1 - tail)
            block = block.clamp(lower, upper)
    if scheme == "affine":
        minimum, maximum = block.min(), block.max()
        scale = (maximum - minimum) / (2**bits - 1)
        if scale == 0:
            return block.clone()
        return ((block - minimum) / scale).round().clamp(0, 2**bits - 1) * scale + minimum
    if scheme == "symmetric":
        maximum = block.abs().max()
        quantized_max = 2 ** (bits - 1) - 1
        if maximum == 0:
            return block.clone()
        scale = maximum / quantized_max
        return (block / scale).round().clamp(-quantized_max, quantized_max) * scale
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
    value = _matrix(matrix)
    if bits < 2:
        raise ApproximationError("quantization bits must be at least 2")
    if group_size <= 0:
        raise ApproximationError("group_size must be positive")
    if clip_percentile is not None and not 0 < clip_percentile <= 100:
        raise ApproximationError("clip_percentile must be in (0, 100]")
    if bits == 32:
        return QuantizedTensor(value.clone(), 0)
    if granularity == "per_tensor":
        return QuantizedTensor(_quantize_block(value, bits, scheme, clip_percentile), 1)
    output = torch.empty_like(value)
    if granularity == "per_row":
        for index in range(value.shape[0]):
            output[index] = _quantize_block(value[index], bits, scheme, clip_percentile)
        return QuantizedTensor(output, value.shape[0])
    if granularity == "per_col":
        for index in range(value.shape[1]):
            output[:, index] = _quantize_block(value[:, index], bits, scheme, clip_percentile)
        return QuantizedTensor(output, value.shape[1])
    if granularity == "per_group":
        flattened = value.flatten()
        result = torch.empty_like(flattened)
        count = math.ceil(len(flattened) / group_size)
        for index in range(count):
            start = index * group_size
            end = min(start + group_size, len(flattened))
            result[start:end] = _quantize_block(flattened[start:end], bits, scheme, clip_percentile)
        return QuantizedTensor(result.reshape_as(value), count)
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
        quantized = quantize_dequantize(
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
