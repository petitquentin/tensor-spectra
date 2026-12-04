"""Analytic low-rank reconstruction curves and weighted variants."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch


class ApproximationError(ValueError):
    """Raised when an approximation input or option is invalid."""


def _matrix(value: torch.Tensor) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.ndim != 2 or min(value.shape) <= 0:
        raise ApproximationError("approximation input must be a non-empty matrix")
    if not bool(torch.isfinite(value).all()):
        raise ApproximationError("approximation input must contain only finite values")
    return value.detach().to(device="cpu").to(dtype=torch.float64)


def resolve_ranks(ranks: Sequence[int | float], matrix_shape: tuple[int, int]) -> list[int]:
    """Resolve absolute or fractional ranks, clipping to the matrix rank ceiling."""
    maximum = min(matrix_shape)
    if maximum <= 0:
        raise ApproximationError("matrix_shape must contain two positive dimensions")
    resolved: set[int] = set()
    for value in ranks:
        if isinstance(value, bool):
            raise ApproximationError("ranks must be positive integers or fractions")
        if isinstance(value, int):
            rank = value
        elif isinstance(value, float) and 0 < value < 1:
            rank = math.ceil(value * maximum)
        else:
            raise ApproximationError("ranks must be positive integers or fractions in (0, 1)")
        if rank <= 0:
            raise ApproximationError("ranks must be positive")
        resolved.add(min(rank, maximum))
    return sorted(resolved)


Decomposition = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def canonical_signs(decomposition: Decomposition) -> Decomposition:
    """Fix the sign of each singular pair so the largest-magnitude entry of ``u_i`` is positive.

    Singular vectors are only defined up to a joint sign flip of ``(u_i, v_i)``, and LAPACK
    builds pick different signs. Reconstructions are sign-invariant, but quantizing the
    factors (combined low-rank + quantization) is not, so the convention makes those errors
    reproducible across platforms.
    """
    left, singular_values, right_h = decomposition
    pivots = left.abs().argmax(dim=0, keepdim=True)
    signs = torch.where(torch.gather(left, 0, pivots) < 0, -1.0, 1.0).to(left.dtype)
    return left * signs, singular_values, right_h * signs.reshape(-1, 1)


def svd64(matrix: torch.Tensor) -> Decomposition:
    """Economy float64 SVD ``(U, S, Vh)`` with canonical signs, for reuse across curves."""
    return canonical_signs(torch.linalg.svd(_matrix(matrix), full_matrices=False))


def reconstruct(decomposition: Decomposition, rank: int) -> torch.Tensor:
    """Rank-``rank`` reconstruction from a precomputed decomposition."""
    left, singular_values, right_h = decomposition
    return (left[:, :rank] * singular_values[:rank]) @ right_h[:rank]


def truncated_svd(matrix: torch.Tensor, rank: int) -> torch.Tensor:
    """Return the optimal rank-k reconstruction in Frobenius/spectral norm."""
    value = _matrix(matrix)
    maximum = min(value.shape)
    if rank <= 0 or rank > maximum:
        raise ApproximationError(f"rank must be between 1 and {maximum}")
    return reconstruct(svd64(value), rank)


def _tail_curves(
    singular_values: torch.Tensor, ranks: list[int], error_norms: Sequence[str]
) -> dict[str, Any]:
    """Relative Frobenius/spectral truncation errors and energy, from singular values."""
    squared = singular_values.square()
    total_squared = squared.sum()
    leading = singular_values[0] if len(singular_values) else torch.tensor(0.0)
    frobenius_errors: list[float] = []
    spectral_errors: list[float] = []
    energy_retained: list[float] = []
    for rank in ranks:
        frobenius = (
            float(torch.sqrt(squared[rank:].sum() / total_squared).item())
            if total_squared > 0
            else 0.0
        )
        spectral = (
            float((singular_values[rank] / leading).item())
            if rank < len(singular_values) and leading > 0
            else 0.0
        )
        frobenius_errors.append(frobenius)
        spectral_errors.append(spectral)
        energy_retained.append(1.0 - frobenius**2)
    cumulative = (
        squared.cumsum(0) / total_squared if total_squared > 0 else torch.zeros_like(squared)
    )
    k_095 = (
        int(torch.searchsorted(cumulative, torch.tensor(0.95, dtype=cumulative.dtype)).item() + 1)
        if total_squared > 0
        else 0
    )
    result: dict[str, Any] = {"ranks": ranks, "k_0.95": k_095, "energy_retained": energy_retained}
    if "frobenius" in error_norms:
        result["frobenius_error"] = frobenius_errors
    if "spectral" in error_norms:
        result["spectral_error"] = spectral_errors
    return result


def _check_norms(error_norms: Sequence[str]) -> None:
    if any(norm not in {"frobenius", "spectral"} for norm in error_norms):
        raise ApproximationError("error_norms may contain only frobenius and spectral")


def low_rank_curve(
    matrix: torch.Tensor,
    ranks: Sequence[int | float],
    *,
    error_norms: Sequence[str] = ("frobenius", "spectral"),
    per_row_error: bool = False,
    decomposition: Decomposition | None = None,
) -> dict[str, Any]:
    """Compute exact SVD-tail reconstruction errors for every requested rank.

    ``decomposition`` may carry a precomputed :func:`svd64` of ``matrix``.
    """
    value = _matrix(matrix)
    resolved = resolve_ranks(ranks, tuple(value.shape))
    _check_norms(error_norms)
    left, singular_values, right_h = decomposition if decomposition is not None else svd64(value)
    result = _tail_curves(singular_values, resolved, error_norms)
    if per_row_error:
        row_errors: list[list[float]] = []
        denominator = torch.linalg.vector_norm(value, dim=1)
        for rank in resolved:
            reconstruction = (left[:, :rank] * singular_values[:rank]) @ right_h[:rank]
            numerator = torch.linalg.vector_norm(value - reconstruction, dim=1)
            relative = torch.where(
                denominator > 0,
                numerator / denominator,
                torch.where(numerator == 0, 0.0, torch.inf),
            )
            row_errors.append(relative.tolist())
        result["per_row_error"] = row_errors
    return result


def whitened_low_rank_curve(
    matrix: torch.Tensor,
    ranks: Sequence[int | float],
    factor: torch.Tensor,
    *,
    side: str = "right",
    error_norms: Sequence[str] = ("frobenius", "spectral"),
) -> dict[str, Any]:
    """Optimal rank-k errors in an input-weighted norm (ASVD / SVD-LLM whitening).

    The norm is ``||E F||_F`` (``side="right"``, columns weighted by ``F``) or ``||F E||_F``
    (``side="left"``). The best rank-k approximation in that norm leaves the SVD tail of the
    weighted matrix ``M F`` (or ``F M``) as its error, so the curve follows from the weighted
    singular values alone. Ranks are resolved against ``matrix``'s own shape.
    """
    value = _matrix(matrix)
    weight = factor.detach().to(device="cpu").to(dtype=torch.float64)
    if side == "right":
        if weight.shape[0] != value.shape[1]:
            raise ApproximationError("a right weighting factor needs one row per matrix column")
        weighted = value @ weight
    elif side == "left":
        if weight.shape[1] != value.shape[0]:
            raise ApproximationError("a left weighting factor needs one column per matrix row")
        weighted = weight @ value
    else:
        raise ApproximationError("side must be 'left' or 'right'")
    return weighted_low_rank_curve(weighted, tuple(value.shape), ranks, error_norms=error_norms)


def weighted_low_rank_curve(
    weighted: torch.Tensor,
    matrix_shape: tuple[int, int],
    ranks: Sequence[int | float],
    *,
    error_norms: Sequence[str] = ("frobenius", "spectral"),
) -> dict[str, Any]:
    """Whitened curve from an already weighted matrix (``M F`` or ``F M``).

    Ranks are resolved against the original ``matrix_shape``.
    """
    resolved = resolve_ranks(ranks, matrix_shape)
    _check_norms(error_norms)
    value = weighted.detach().to(device="cpu").to(dtype=torch.float64)
    singular_values = torch.linalg.svdvals(value)[: min(matrix_shape)]
    return _tail_curves(singular_values, resolved, error_norms)
