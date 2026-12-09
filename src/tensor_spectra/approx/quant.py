"""Uniform affine/symmetric quantize-dequantize simulation."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from tensor_spectra.approx.low_rank import ApproximationError, _matrix


@dataclass(frozen=True, slots=True)
class QuantizedTensor:
    value: torch.Tensor
    scale_count: int
    # Integer code of every entry (same shape as ``value``), when requested.
    codes: torch.Tensor | None = None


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


def _prepare_blocks(
    blocks: torch.Tensor, scheme: str, clip_percentile: float | None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-width-independent part of block quantization: clipping and per-row ranges.

    Returns ``(blocks, low, high)``: for ``affine`` the row minimum and maximum, for
    ``symmetric`` the row absolute maximum (twice).
    """
    if scheme not in {"affine", "symmetric"}:
        raise ApproximationError("quantization scheme must be affine or symmetric")
    if clip_percentile is not None:
        if scheme == "symmetric":
            bound = _row_quantile(blocks.abs(), clip_percentile / 100)
            blocks = blocks.clamp(-bound, bound)
        else:
            tail = (100 - clip_percentile) / 200
            blocks = blocks.clamp(_row_quantile(blocks, tail), _row_quantile(blocks, 1 - tail))
    if scheme == "affine":
        return blocks, blocks.amin(dim=1, keepdim=True), blocks.amax(dim=1, keepdim=True)
    maximum = blocks.abs().amax(dim=1, keepdim=True)
    return blocks, maximum, maximum


def _apply_bits_with_codes(
    prepared: tuple[torch.Tensor, torch.Tensor, torch.Tensor], bits: int, scheme: str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantized blocks and their integer codes at one bit width (one scale per row).

    A degenerate row (zero range) is kept exactly and gets code 0.
    """
    blocks, low, high = prepared
    if scheme == "affine":
        scale = (high - low) / (2**bits - 1)
        degenerate = scale == 0
        safe_scale = torch.where(degenerate, torch.ones_like(scale), scale)
        codes = ((blocks - low) / safe_scale).round().clamp(0, 2**bits - 1)
        quantized = codes * safe_scale + low
    else:
        quantized_max = 2 ** (bits - 1) - 1
        degenerate = high == 0
        scale = torch.where(degenerate, torch.ones_like(high), high / quantized_max)
        codes = (blocks / scale).round().clamp(-quantized_max, quantized_max)
        quantized = codes * scale
    return (
        torch.where(degenerate, blocks, quantized),
        torch.where(degenerate, torch.zeros_like(codes), codes),
    )


def _apply_bits(
    prepared: tuple[torch.Tensor, torch.Tensor, torch.Tensor], bits: int, scheme: str
) -> torch.Tensor:
    """Quantize-dequantize prepared blocks at one bit width (one scale per row)."""
    return _apply_bits_with_codes(prepared, bits, scheme)[0]


def _quantize_blocks(
    blocks: torch.Tensor,
    bits: int,
    scheme: str,
    clip_percentile: float | None,
) -> torch.Tensor:
    """Quantize-dequantize every row of ``blocks`` independently (one scale per row)."""
    return _apply_bits(_prepare_blocks(blocks, scheme, clip_percentile), bits, scheme)


def _block_layout(
    value: torch.Tensor, granularity: str, group_size: int
) -> tuple[list[torch.Tensor], Callable[[list[torch.Tensor]], torch.Tensor], int]:
    """Split ``value`` into rows-of-blocks views, with the inverse and the scale count."""
    if granularity == "per_tensor":
        return [value.reshape(1, -1)], lambda parts: parts[0].reshape_as(value), 1
    if granularity == "per_row":
        return [value], lambda parts: parts[0], value.shape[0]
    if granularity == "per_col":
        return (
            [value.transpose(0, 1)],
            lambda parts: parts[0].transpose(0, 1).contiguous(),
            value.shape[1],
        )
    if granularity == "per_group":
        flattened = value.flatten()
        full = (len(flattened) // group_size) * group_size
        blocks = []
        if full:
            blocks.append(flattened[:full].reshape(-1, group_size))
        if full < len(flattened):
            blocks.append(flattened[full:].reshape(1, -1))
        return (
            blocks,
            lambda parts: torch.cat([part.flatten() for part in parts]).reshape_as(value),
            math.ceil(len(flattened) / group_size),
        )
    raise ApproximationError("granularity must be per_tensor, per_row, per_col, or per_group")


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
    return _quantize_dequantize_many(
        _matrix(matrix),
        [bits],
        scheme=scheme,
        granularity=granularity,
        group_size=group_size,
        clip_percentile=clip_percentile,
    )[0]


def _quantize_dequantize_many(
    value: torch.Tensor,
    widths: Sequence[int],
    *,
    scheme: str,
    granularity: str,
    group_size: int,
    clip_percentile: float | None,
    with_codes: bool = False,
) -> list[QuantizedTensor]:
    """Quantize a validated float64 matrix at several bit widths.

    Block layout, clipping, and per-block ranges are computed once and shared by all widths;
    each result is identical to quantizing at that width alone. ``with_codes`` also returns
    the integer code of every entry.
    """
    if any(bits < 2 for bits in widths):
        raise ApproximationError("quantization bits must be at least 2")
    if group_size <= 0:
        raise ApproximationError("group_size must be positive")
    if clip_percentile is not None and not 0 < clip_percentile <= 100:
        raise ApproximationError("clip_percentile must be in (0, 100]")
    if scheme not in {"affine", "symmetric"}:
        raise ApproximationError("quantization scheme must be affine or symmetric")
    blocks, reassemble, scale_count = _block_layout(value, granularity, group_size)
    prepared = (
        [_prepare_blocks(part, scheme, clip_percentile) for part in blocks]
        if any(bits != 32 for bits in widths)
        else []
    )
    if not with_codes:
        return [
            QuantizedTensor(value.clone(), 0)
            if bits == 32
            else QuantizedTensor(
                reassemble([_apply_bits(part, bits, scheme) for part in prepared]), scale_count
            )
            for bits in widths
        ]
    if 32 in widths:
        raise ApproximationError("integer codes are not available for unquantized (32-bit) values")
    results: list[QuantizedTensor] = []
    for bits in widths:
        parts = [_apply_bits_with_codes(part, bits, scheme) for part in prepared]
        results.append(
            QuantizedTensor(
                reassemble([part[0] for part in parts]),
                scale_count,
                reassemble([part[1] for part in parts]),
            )
        )
    return results


def quantization_curve(
    matrix: torch.Tensor,
    bits: Sequence[int],
    *,
    scheme: str = "affine",
    granularity: str = "per_tensor",
    group_size: int = 128,
    clip_percentile: float | None = None,
    center: bool = False,
) -> dict[str, Any]:
    """Compute reconstruction error, MSE, and SQNR across bit widths.

    ``center`` quantizes ``A - 1 mu^T`` and adds the exact column mean back; errors stay
    relative to ``A``.
    """
    value = _matrix(matrix)
    mean = value.mean(dim=0) if center else None
    widths = sorted(set(bits))
    norm_squared = value.square().sum()
    norm = torch.sqrt(norm_squared)
    errors: list[float] = []
    mean_squared_errors: list[float] = []
    sqnr: list[float] = []
    scale_counts: list[int] = []
    quantized_widths = _quantize_dequantize_many(
        value - mean if mean is not None else value,
        widths,
        scheme=scheme,
        granularity=granularity,
        group_size=group_size,
        clip_percentile=clip_percentile,
    )
    for quantized in quantized_widths:
        reconstruction = quantized.value + mean if mean is not None else quantized.value
        residual_squared = (value - reconstruction).square().sum()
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
    result: dict[str, Any] = {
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
    if center:
        result["centered"] = True
    return result
