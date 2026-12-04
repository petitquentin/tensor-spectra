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
    return value.detach().to(dtype=torch.float64, device="cpu")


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


def _weighting_factor(
    matrix: torch.Tensor, calibration: torch.Tensor | None
) -> tuple[torch.Tensor, torch.Tensor]:
    samples = matrix if calibration is None else _matrix(calibration)
    if samples.shape[1] != matrix.shape[1]:
        raise ApproximationError("calibration and approximated matrix must share columns")
    covariance = samples.transpose(0, 1) @ samples / max(samples.shape[0], 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    tolerance = torch.finfo(torch.float64).eps * max(covariance.shape)
    roots = eigenvalues.clamp_min(0).sqrt()
    inverse_roots = torch.where(roots > tolerance, roots.reciprocal(), torch.zeros_like(roots))
    factor = (eigenvectors * roots) @ eigenvectors.transpose(0, 1)
    inverse = (eigenvectors * inverse_roots) @ eigenvectors.transpose(0, 1)
    return factor, inverse


def low_rank_curve(
    matrix: torch.Tensor,
    ranks: Sequence[int | float],
    *,
    error_norms: Sequence[str] = ("frobenius", "spectral"),
    whiten: bool = False,
    calibration: torch.Tensor | None = None,
    per_row_error: bool = False,
    decomposition: Decomposition | None = None,
) -> dict[str, Any]:
    """Compute exact SVD-tail reconstruction errors for every requested rank.

    ``decomposition`` may carry a precomputed :func:`svd64` of ``matrix``; it is only
    used for the unweighted (non-whitened) curve.
    """
    value = _matrix(matrix)
    resolved = resolve_ranks(ranks, tuple(value.shape))
    if any(norm not in {"frobenius", "spectral"} for norm in error_norms):
        raise ApproximationError("error_norms may contain only frobenius and spectral")
    analyzed = value
    inverse_factor = None
    if whiten:
        factor, inverse_factor = _weighting_factor(value, calibration)
        analyzed = value @ factor
    if decomposition is not None and not whiten:
        left, singular_values, right_h = decomposition
    else:
        left, singular_values, right_h = torch.linalg.svd(analyzed, full_matrices=False)
    squared = singular_values.square()
    total_squared = squared.sum()
    spectral_denominator = singular_values[0]
    frobenius_errors: list[float] = []
    spectral_errors: list[float] = []
    energy_retained: list[float] = []
    row_errors: list[list[float]] = []
    for rank in resolved:
        tail_squared = squared[rank:].sum()
        frobenius = (
            float(torch.sqrt(tail_squared / total_squared).item()) if total_squared > 0 else 0.0
        )
        spectral = (
            float((singular_values[rank] / spectral_denominator).item())
            if rank < len(singular_values) and spectral_denominator > 0
            else 0.0
        )
        frobenius_errors.append(frobenius)
        spectral_errors.append(spectral)
        energy_retained.append(1.0 - frobenius**2)
        if per_row_error:
            reconstruction = (left[:, :rank] * singular_values[:rank]) @ right_h[:rank]
            if inverse_factor is not None:
                reconstruction = reconstruction @ inverse_factor
                reference = value
            else:
                reference = analyzed
            numerator = torch.linalg.vector_norm(reference - reconstruction, dim=1)
            denominator = torch.linalg.vector_norm(reference, dim=1)
            relative = torch.where(
                denominator > 0,
                numerator / denominator,
                torch.where(numerator == 0, 0.0, torch.inf),
            )
            row_errors.append(relative.tolist())
    cumulative = (
        squared.cumsum(0) / total_squared if total_squared > 0 else torch.zeros_like(squared)
    )
    k_095 = (
        int(torch.searchsorted(cumulative, torch.tensor(0.95, dtype=cumulative.dtype)).item() + 1)
        if total_squared > 0
        else 0
    )
    result: dict[str, Any] = {
        "ranks": resolved,
        "whitened": whiten,
        "k_0.95": k_095,
        "energy_retained": energy_retained,
    }
    if "frobenius" in error_norms:
        result["frobenius_error"] = frobenius_errors
    if "spectral" in error_norms:
        result["spectral_error"] = spectral_errors
    if per_row_error:
        result["per_row_error"] = row_errors
    return result
