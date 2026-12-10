"""Low-rank factor quantization and error-vs-memory Pareto analysis."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
import torch

from tensor_spectra.approx.low_rank import (
    ApproximationError,
    Decomposition,
    _matrix,
    center_columns,
    resolve_ranks,
    svd64,
)
from tensor_spectra.approx.quant import QuantizedTensor, _quantize_dequantize_many

# Bits stored per scale (and zero point for affine) and per exact column-mean value.
_SCALE_BITS = {"affine": 64, "symmetric": 32}
_MEAN_BITS = 32


@dataclass(frozen=True, slots=True)
class FactorQuantization:
    """How one low-rank factor is quantized."""

    bits: tuple[int, ...]
    scheme: str = "affine"
    granularity: str = "per_tensor"
    group_size: int = 128
    clip_percentile: float | None = None

    def describe(self) -> dict[str, Any]:
        return {
            "bits": list(self.bits),
            "scheme": self.scheme,
            "granularity": self.granularity,
            "group_size": self.group_size if self.granularity == "per_group" else None,
            "clip_percentile": self.clip_percentile,
        }


def _quantize(
    factor: torch.Tensor, options: FactorQuantization, with_codes: bool
) -> list[QuantizedTensor]:
    return _quantize_dequantize_many(
        factor,
        list(options.bits),
        scheme=options.scheme,
        granularity=options.granularity,
        group_size=options.group_size,
        clip_percentile=options.clip_percentile,
        with_codes=with_codes,
    )


def _occupancy(codes: torch.Tensor) -> tuple[list[int], list[float]]:
    """Distinct codes used and Shannon entropy (bits) of each column of ``codes``."""
    levels: list[int] = []
    entropies: list[float] = []
    for column in codes.transpose(0, 1):
        _, counts = torch.unique(column, return_counts=True)
        probabilities = counts.to(torch.float64) / column.numel()
        levels.append(int(counts.numel()))
        entropies.append(float(-(probabilities * probabilities.log2()).sum()) + 0.0)
    return levels, entropies


def _factors(
    decomposition: Decomposition, rank: int, factorization: str
) -> tuple[torch.Tensor, torch.Tensor]:
    left, singular_values, right_h = decomposition
    if factorization == "u_sigma":
        return left[:, :rank] * singular_values[:rank], right_h[:rank]
    if factorization == "sqrt_sigma":
        root = singular_values[:rank].sqrt()
        return left[:, :rank] * root, root.unsqueeze(1) * right_h[:rank]
    raise ApproximationError("factorization must be u_sigma or sqrt_sigma")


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
    factorization: str = "u_sigma",
    left: FactorQuantization | None = None,
    right: FactorQuantization | None = None,
    paired_bits: bool | None = None,
    center: bool = False,
    occupied_levels: bool = False,
) -> dict[str, Any]:
    """Quantize truncated-SVD factors ``A B`` and select the best point under each budget.

    By default ``A = U_k S_k`` (``[R, k]``) and ``B = V_k^T`` (``[k, C]``) are quantized with
    the same options and the same bit width (``bits``); granularities apply to each factor as
    stored, so one scale per direction is ``per_col`` for ``A`` and ``per_row`` for ``B``.
    ``factorization='sqrt_sigma'`` splits the singular values evenly (``A = U_k S_k^1/2``,
    ``B = S_k^1/2 V_k^T``); ``left``/``right`` set each factor's bit widths and quantization
    options. Unless ``paired_bits`` (default: neither ``left`` nor ``right`` given), every
    pair of their widths is evaluated; paired factors take the same width. ``center``
    factorizes ``A - 1 mu^T`` and adds the column mean ``mu`` back exactly (stored at 32 bits
    per value, counted in the memory). ``occupied_levels`` reports, per direction (column of
    ``A``, row of ``B``), the number of distinct codes actually used and their entropy.
    Errors are always relative to ``matrix``.

    ``decomposition`` may carry a precomputed decomposition (of the centered matrix when
    ``center``) with at least ``max(ranks)`` leading vectors.
    """
    value = _matrix(matrix)
    resolved_ranks = resolve_ranks(ranks, tuple(value.shape))
    base = FactorQuantization(
        tuple(sorted(set(bits))), scheme, granularity, group_size, clip_percentile
    )
    left_options = left or base
    right_options = right or base
    paired = (left is None and right is None) if paired_bits is None else paired_bits
    if paired and left_options.bits != right_options.bits:
        raise ApproximationError("paired_bits needs the same bit widths on both factors")
    mean_bits = 0
    target = value
    mean: torch.Tensor | None = None
    if center:
        target, mean = center_columns(value)
        mean_bits = value.shape[1] * _MEAN_BITS
    if decomposition is None:
        decomposition = svd64(target)
    norm = torch.linalg.matrix_norm(value)
    rows, columns = value.shape
    surface: list[dict[str, Any]] = []
    for rank in resolved_ranks:
        left_factor, right_factor = _factors(decomposition, rank, factorization)
        lefts = _quantize(left_factor, left_options, occupied_levels)
        rights = _quantize(right_factor, right_options, occupied_levels)
        if paired:
            pairs = [(index, index) for index in range(len(left_options.bits))]
        else:
            pairs = list(product(range(len(left_options.bits)), range(len(right_options.bits))))
        for left_index, right_index in pairs:
            quantized_left, quantized_right = lefts[left_index], rights[right_index]
            reconstruction = quantized_left.value @ quantized_right.value
            if mean is not None:
                reconstruction = reconstruction + mean
            error = (
                float((torch.linalg.matrix_norm(value - reconstruction) / norm).item())
                if norm > 0
                else 0.0
            )
            left_bits = left_options.bits[left_index]
            right_bits = right_options.bits[right_index]
            factor_bits = (rows * left_bits + columns * right_bits) * rank
            overhead_bits = (
                quantized_left.scale_count * _SCALE_BITS[left_options.scheme]
                + quantized_right.scale_count * _SCALE_BITS[right_options.scheme]
            )
            total_bits = factor_bits + overhead_bits + mean_bits
            point: dict[str, Any] = {
                "rank": rank,
                "bits": left_bits if left_bits == right_bits else None,
                "frobenius_error": error,
                "factor_bits": factor_bits,
                "scale_zero_point_bits": overhead_bits,
                "total_bits": total_bits,
                "total_bytes": math.ceil(total_bits / 8),
                "bits_per_value": total_bits / (rows * columns),
            }
            if not paired:
                point["left_bits"] = left_bits
                point["right_bits"] = right_bits
            if center:
                point["mean_bits"] = mean_bits
            if occupied_levels:
                assert quantized_left.codes is not None and quantized_right.codes is not None
                left_levels, left_entropy = _occupancy(quantized_left.codes)
                right_levels, right_entropy = _occupancy(quantized_right.codes.transpose(0, 1))
                point["occupied_levels"] = {
                    "left": left_levels,
                    "right": right_levels,
                    "left_entropy_bits": left_entropy,
                    "right_entropy_bits": right_entropy,
                }
            surface.append(point)
    result: dict[str, Any] = {
        "dense_baseline_bits": rows * columns * 32,
        **_operating_points(surface, budgets_bits_per_value, paired=paired),
    }
    customized = left is not None or right is not None
    if customized or not paired or factorization != "u_sigma" or center or occupied_levels:
        result["factors"] = {
            "factorization": factorization,
            "centered": center,
            "paired_bits": paired,
            "left": left_options.describe(),
            "right": right_options.describe(),
        }
    return result


def _operating_points(
    surface: list[dict[str, Any]], budgets_bits_per_value: Sequence[float], *, paired: bool
) -> dict[str, Any]:
    """Pareto front of ``surface`` and its lowest-error point under each memory budget."""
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
        selection: dict[str, Any] = {
            "budget_bits_per_value": budget,
            "best_error": selected["frobenius_error"] if selected else None,
            "chosen_rank": selected["rank"] if selected else None,
            "chosen_bits": selected["bits"] if selected else None,
            "total_bits": selected["total_bits"] if selected else None,
            "total_bytes": selected["total_bytes"] if selected else None,
        }
        if not paired:
            selection["chosen_left_bits"] = selected["left_bits"] if selected else None
            selection["chosen_right_bits"] = selected["right_bits"] if selected else None
        selections.append(selection)
    result: dict[str, Any] = {
        "surface": surface,
        "pareto": pareto,
        "budgets_bits_per_value": budgets,
        "best_error": [item["best_error"] for item in selections],
        "chosen_rank": [item["chosen_rank"] for item in selections],
        "chosen_bits": [item["chosen_bits"] for item in selections],
        "budget_selection": selections,
    }
    if not paired:
        result["chosen_left_bits"] = [item["chosen_left_bits"] for item in selections]
        result["chosen_right_bits"] = [item["chosen_right_bits"] for item in selections]
    return result


def _configuration(point: Mapping[str, Any]) -> tuple[int, int | None, int | None]:
    """The ``(rank, left bits, right bits)`` a surface point was evaluated at."""
    return (
        point["rank"],
        point.get("left_bits", point["bits"]),
        point.get("right_bits", point["bits"]),
    )


def shared_operating_points(
    results: Sequence[Mapping[str, Any]], budgets_bits_per_value: Sequence[float]
) -> dict[str, Any]:
    """One ``(rank, bits)`` for every matrix: budgets selected on the aggregate surface.

    ``results`` are :func:`combined_pareto` outputs of several matrices. A configuration
    evaluated for all of them becomes one aggregate point: ``frobenius_error`` is the mean
    of their relative errors, ``total_bits`` their sum and ``bits_per_value`` the total
    over all their values. Pareto front and budget selections are then taken on these
    points, so each chosen rank and width yields the reported error.
    """
    if not results:
        raise ApproximationError("shared operating points need at least one combined result")
    paired = "chosen_left_bits" not in results[0]
    by_configuration: dict[tuple[int, int | None, int | None], list[Mapping[str, Any]]] = {}
    for result in results:
        for point in result["surface"]:
            by_configuration.setdefault(_configuration(point), []).append(point)
    values = sum(result["dense_baseline_bits"] // 32 for result in results)
    surface: list[dict[str, Any]] = []
    for configuration, points in by_configuration.items():
        if len(points) != len(results):
            continue
        rank, left_bits, right_bits = configuration
        total_bits = sum(point["total_bits"] for point in points)
        aggregate: dict[str, Any] = {
            "rank": rank,
            "bits": left_bits if left_bits == right_bits else None,
            "frobenius_error": float(np.mean([point["frobenius_error"] for point in points])),
            "total_bits": total_bits,
            "total_bytes": math.ceil(total_bits / 8),
            "bits_per_value": total_bits / values,
        }
        if not paired:
            aggregate["left_bits"] = left_bits
            aggregate["right_bits"] = right_bits
        surface.append(aggregate)
    return {
        "matrix_count": len(results),
        **_operating_points(surface, budgets_bits_per_value, paired=paired),
    }
