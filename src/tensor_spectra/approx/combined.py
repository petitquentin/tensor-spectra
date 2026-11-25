"""Low-rank factor quantization and error-vs-memory Pareto analysis."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch

from tensor_spectra.approx.low_rank import Decomposition, _matrix, resolve_ranks
from tensor_spectra.approx.quant import _quantize_dequantize_validated


def combined_pareto(
    matrix: torch.Tensor,
    ranks: Sequence[int | float],
    bits: Sequence[int],
    budgets_bits_per_value: Sequence[float],
    *,
    scheme: str = "affine",
    granularity: str = "per_tensor",
    group_size: int = 128,
    clip_percentile: float | None = None,
    decomposition: Decomposition | None = None,
) -> dict[str, Any]:
    """Quantize truncated-SVD factors and select the best point under each budget.

    ``decomposition`` may carry a precomputed ``svd64(matrix)`` to avoid recomputing it.
    """
    value = _matrix(matrix)
    resolved_ranks = resolve_ranks(ranks, tuple(value.shape))
    widths = sorted(set(bits))
    left, singular_values, right_h = (
        decomposition if decomposition is not None else torch.linalg.svd(value, full_matrices=False)
    )
    norm = torch.linalg.matrix_norm(value)
    rows, columns = value.shape
    overhead_per_scale = 64 if scheme == "affine" else 32
    surface: list[dict[str, Any]] = []
    for rank in resolved_ranks:
        left_factor = left[:, :rank] * singular_values[:rank]
        right_factor = right_h[:rank]
        for width in widths:
            quantized_left = _quantize_dequantize_validated(
                left_factor,
                width,
                scheme=scheme,
                granularity=granularity,
                group_size=group_size,
                clip_percentile=clip_percentile,
            )
            quantized_right = _quantize_dequantize_validated(
                right_factor,
                width,
                scheme=scheme,
                granularity=granularity,
                group_size=group_size,
                clip_percentile=clip_percentile,
            )
            reconstruction = quantized_left.value @ quantized_right.value
            error = (
                float((torch.linalg.matrix_norm(value - reconstruction) / norm).item())
                if norm > 0
                else 0.0
            )
            factor_bits = (rows + columns) * rank * width
            scale_count = quantized_left.scale_count + quantized_right.scale_count
            overhead_bits = scale_count * overhead_per_scale
            total_bits = factor_bits + overhead_bits
            surface.append(
                {
                    "rank": rank,
                    "bits": width,
                    "frobenius_error": error,
                    "factor_bits": factor_bits,
                    "scale_zero_point_bits": overhead_bits,
                    "total_bits": total_bits,
                    "total_bytes": math.ceil(total_bits / 8),
                    "bits_per_value": total_bits / (rows * columns),
                }
            )
    pareto: list[dict[str, Any]] = []
    best_error = math.inf
    for point in sorted(surface, key=lambda item: (item["total_bits"], item["frobenius_error"])):
        if point["frobenius_error"] < best_error:
            pareto.append(point)
            best_error = point["frobenius_error"]

    budgets = sorted(set(float(value) for value in budgets_bits_per_value))
    selections: list[dict[str, Any]] = []
    for budget in budgets:
        candidates = [point for point in surface if point["bits_per_value"] <= budget]
        selected = min(
            candidates,
            key=lambda item: (item["frobenius_error"], item["total_bits"]),
            default=None,
        )
        selections.append(
            {
                "budget_bits_per_value": budget,
                "best_error": selected["frobenius_error"] if selected else None,
                "chosen_rank": selected["rank"] if selected else None,
                "chosen_bits": selected["bits"] if selected else None,
                "total_bits": selected["total_bits"] if selected else None,
                "total_bytes": selected["total_bytes"] if selected else None,
            }
        )
    return {
        "dense_baseline_bits": rows * columns * 32,
        "surface": surface,
        "pareto": pareto,
        "budgets_bits_per_value": budgets,
        "best_error": [item["best_error"] for item in selections],
        "chosen_rank": [item["chosen_rank"] for item in selections],
        "chosen_bits": [item["chosen_bits"] for item in selections],
        "budget_selection": selections,
    }
