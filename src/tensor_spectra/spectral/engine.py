"""Pure fp32 thin-SVD spectral and numerical analysis."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from tensor_spectra.config import AnalysisConfig
from tensor_spectra.spectral.options import SpectralOptions, resolve_options

OUTLIER_IQR_MULTIPLIER = 1.5


class SpectralInputError(ValueError):
    """Raised for malformed matrix or spectrum inputs."""


def _matrix_tensor(matrix: torch.Tensor | np.ndarray | Sequence[Sequence[float]]) -> torch.Tensor:
    try:
        tensor = torch.as_tensor(matrix)
    except (TypeError, ValueError) as exc:
        raise SpectralInputError("matrix must be convertible to a numeric tensor") from exc
    if tensor.ndim != 2 or tensor.shape[0] == 0 or tensor.shape[1] == 0:
        raise SpectralInputError("matrix must be non-empty and two-dimensional")
    if tensor.is_complex():
        raise SpectralInputError("complex matrices are not supported")
    return tensor.detach().to(dtype=torch.float32, device="cpu")


def _rank_tolerance(singular_values: torch.Tensor, shape: tuple[int, int]) -> float:
    if not len(singular_values) or singular_values[0] == 0:
        return 0.0
    return float(torch.finfo(torch.float32).eps * max(shape) * singular_values[0].item())


def _clean_spectrum(singular_values: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    tolerance = _rank_tolerance(singular_values, shape)
    return torch.where(singular_values > tolerance, singular_values, 0.0)


def _key(value: float) -> str:
    return format(value, "g")


def _distribution_effective_rank(weights: torch.Tensor) -> float:
    total = weights.sum()
    if total <= 0:
        return 0.0
    probabilities = weights[weights > 0] / total
    entropy = -(probabilities * probabilities.log()).sum()
    return float(entropy.exp().item())


def _energy_ranks(singular_values: torch.Tensor, thresholds: tuple[float, ...]) -> dict[str, int]:
    squared = singular_values.square()
    total = squared.sum()
    if total <= 0:
        return {_key(threshold): 0 for threshold in thresholds}
    cumulative = squared.cumsum(dim=0) / total
    return {
        _key(threshold): int(
            torch.searchsorted(
                cumulative,
                torch.tensor(threshold, dtype=cumulative.dtype, device=cumulative.device),
            ).item()
            + 1
        )
        for threshold in thresholds
    }


def _decay_fit(
    singular_values: torch.Tensor,
    decay_type: str,
    index_range: tuple[int, int | None],
) -> dict[str, Any]:
    values = singular_values.detach().cpu().numpy().astype(np.float64)
    indices = np.arange(1, len(values) + 1, dtype=np.float64)
    start, configured_end = index_range
    end = len(values) if configured_end is None else min(configured_end, len(values))
    mask = (indices >= start) & (indices <= end) & (values > 0)
    selected_values = values[mask]
    selected_indices = indices[mask]
    coefficient_name = "alpha" if decay_type == "power_law" else "beta"
    result: dict[str, Any] = {
        "type": decay_type,
        coefficient_name: None,
        "r2": None,
        "index_range": [start, configured_end],
        "n_points": int(mask.sum()),
    }
    if len(selected_values) < 2:
        return result

    x = np.log(selected_indices) if decay_type == "power_law" else selected_indices
    y = np.log(selected_values)
    design = np.column_stack((np.ones_like(x), x))
    intercept, slope = np.linalg.lstsq(design, y, rcond=None)[0]
    predicted = intercept + slope * x
    residual_sum = float(np.square(y - predicted).sum())
    total_sum = float(np.square(y - y.mean()).sum())
    r2 = 1.0 if total_sum == 0 and residual_sum == 0 else 1 - residual_sum / total_sum
    result[coefficient_name] = float(-slope)
    result["r2"] = float(r2)
    return result


def _norm_summary(values: torch.Tensor) -> dict[str, float]:
    return {
        "max": float(values.max().item()),
        "mean": float(values.mean().item()),
        "p50": float(torch.quantile(values, 0.50).item()),
        "p99": float(torch.quantile(values, 0.99).item()),
    }


def _column_statistics(matrix: torch.Tensor) -> dict[str, list[float]]:
    dynamic_range = matrix.max(dim=0).values - matrix.min(dim=0).values
    centered = matrix - matrix.mean(dim=0, keepdim=True)
    second_moment = centered.square().mean(dim=0)
    fourth_moment = centered.pow(4).mean(dim=0)
    excess_kurtosis = torch.where(
        second_moment > 0,
        fourth_moment / second_moment.square() - 3,
        torch.zeros_like(second_moment),
    )
    return {
        "dynamic_range": dynamic_range.detach().cpu().tolist(),
        "excess_kurtosis": excess_kurtosis.detach().cpu().tolist(),
    }


def _axis_value_statistics(matrix: torch.Tensor, dim: int) -> dict[str, torch.Tensor]:
    return {
        "min": matrix.min(dim=dim).values.detach().cpu(),
        "max": matrix.max(dim=dim).values.detach().cpu(),
        "positive_count": (matrix > 0).sum(dim=dim).detach().cpu(),
        "negative_count": (matrix < 0).sum(dim=dim).detach().cpu(),
        "zero_count": (matrix == 0).sum(dim=dim).detach().cpu(),
        "mean": matrix.mean(dim=dim).detach().cpu(),
        "median": matrix.median(dim=dim).values.detach().cpu(),
        "variance": matrix.var(dim=dim, unbiased=False).detach().cpu(),
        "std": matrix.std(dim=dim, unbiased=False).detach().cpu(),
        "q25": torch.quantile(matrix, 0.25, dim=dim).detach().cpu(),
        "q75": torch.quantile(matrix, 0.75, dim=dim).detach().cpu(),
    }


def _spectrum_metrics(
    singular_values: torch.Tensor,
    shape: tuple[int, int],
    options: SpectralOptions,
    *,
    truncated: bool,
) -> dict[str, Any]:
    cleaned = _clean_spectrum(singular_values, shape)
    spectral = float(singular_values[0].item()) if len(singular_values) else 0.0
    frobenius = float(torch.linalg.vector_norm(singular_values).item())
    nuclear = float(singular_values.sum().item())
    algebraic_rank = int((cleaned > 0).sum().item())
    full_size = min(shape)
    stable_rank = frobenius**2 / spectral**2 if spectral > 0 else 0.0
    condition_lower_bound = (
        spectral / float(cleaned[-1].item()) if len(cleaned) and cleaned[-1] > 0 else math.inf
    )
    condition = math.inf if algebraic_rank < full_size else condition_lower_bound

    result: dict[str, Any] = {
        "shape": list(shape),
        "analysis_dtype": "float32",
        "valid": True,
        "issues": ["zero_matrix"] if spectral == 0 else [],
        "spectrum": f"truncated@{len(cleaned)}" if truncated else "full",
        "singular_values": singular_values.detach().cpu().tolist(),
        "norms": {
            "frobenius": frobenius,
            "spectral": spectral,
            "nuclear": nuclear,
        },
        "rank": {
            "algebraic": algebraic_rank,
            "stable": stable_rank,
            "effective_entropy": _distribution_effective_rank(singular_values),
            "effective_entropy_squared": _distribution_effective_rank(singular_values.square()),
            "numerical": {
                _key(tolerance): int((singular_values > tolerance * spectral).sum().item())
                if spectral > 0
                else 0
                for tolerance in options.numerical_rank_tol_rel
            },
        },
        "energy_rank": _energy_ranks(cleaned, options.energy_thresholds),
        "condition_number": condition_lower_bound if truncated else condition,
        "decay": _decay_fit(cleaned, options.decay_type, options.decay_index_range),
    }
    if truncated:
        result["metric_status"] = {
            "norms.frobenius": "partial_lower_bound",
            "norms.spectral": "exact",
            "norms.nuclear": "partial_lower_bound",
            "rank.algebraic": "partial_lower_bound",
            "rank.stable": "partial_lower_bound",
            "rank.effective_entropy": "partial_lower_bound",
            "rank.effective_entropy_squared": "partial_lower_bound",
            "rank.numerical": "partial_lower_bound",
            "energy_rank": "partial_top_k_normalization",
            "condition_number": "lower_bound",
            "decay": "partial_top_k_fit",
        }
    return result


def _invalid_result(shape: tuple[int, int], issue: str) -> dict[str, Any]:
    return {
        "shape": list(shape),
        "analysis_dtype": "float32",
        "valid": False,
        "issues": [issue],
        "spectrum": "unavailable",
        "singular_values": [],
        "norms": None,
        "rank": None,
        "energy_rank": None,
        "condition_number": None,
        "decay": None,
        "row_norm_stats": None,
        "col_norm_stats": None,
        "column_stats": None,
        "row_value_stats": None,
        "col_value_stats": None,
        "coherence": None,
        "singular_vectors": None,
    }


def analyze_matrix(
    matrix: torch.Tensor | np.ndarray | Sequence[Sequence[float]],
    options: SpectralOptions | AnalysisConfig | None = None,
) -> dict[str, Any]:
    """Analyze one matrix with an fp32 economy SVD and no I/O or global state."""
    resolved = resolve_options(options)
    tensor = _matrix_tensor(matrix)
    shape = (tensor.shape[0], tensor.shape[1])
    if not bool(torch.isfinite(tensor).all()):
        return _invalid_result(shape, "non_finite_input")

    if resolved.compute_singular_vectors:
        left, singular_values, right_h = torch.linalg.svd(tensor, full_matrices=False)
    else:
        singular_values = torch.linalg.svdvals(tensor)
        left = right_h = None
    result = _spectrum_metrics(singular_values, shape, resolved, truncated=False)

    if resolved.per_row_norms:
        result["row_norm_stats"] = _norm_summary(torch.linalg.vector_norm(tensor, dim=1))
    else:
        result["row_norm_stats"] = None
    if resolved.per_col_norms:
        column_norms = torch.linalg.vector_norm(tensor, dim=0)
        column_summary = _norm_summary(column_norms)
        q1 = torch.quantile(column_norms, 0.25)
        q3 = torch.quantile(column_norms, 0.75)
        outlier_threshold = q3 + OUTLIER_IQR_MULTIPLIER * (q3 - q1)
        result["col_norm_stats"] = {
            **column_summary,
            "outlier_count": int((column_norms > outlier_threshold).sum().item()),
            "outlier_threshold": float(outlier_threshold.item()),
        }
        result["column_stats"] = _column_statistics(tensor)
    else:
        result["col_norm_stats"] = None
        result["column_stats"] = None

    result["row_value_stats"] = (
        _axis_value_statistics(tensor, dim=1) if resolved.per_row_value_stats else None
    )
    result["col_value_stats"] = (
        _axis_value_statistics(tensor, dim=0) if resolved.per_col_value_stats else None
    )

    if left is not None and right_h is not None:
        algebraic_rank = result["rank"]["algebraic"]
        vector_count = min(resolved.top_k_vectors, algebraic_rank, left.shape[1])
        top_left = left[:, :vector_count]
        top_right = right_h[:vector_count, :].transpose(0, 1)
        if algebraic_rank == 0:
            coherence = 0.0
            coherence_k = 0
        else:
            coherence_k = min(vector_count, algebraic_rank)
            leverage = top_left[:, :coherence_k].square().sum(dim=1)
            coherence = float(shape[0] / coherence_k * leverage.max().item())
        result["coherence"] = {"value": coherence, "k": coherence_k}
        result["singular_vectors"] = {
            "left": top_left.detach(),
            "right": top_right.detach(),
        }
    else:
        result["coherence"] = None
        result["singular_vectors"] = None
    return result


def analyze_spectrum(
    singular_values: torch.Tensor | np.ndarray | Sequence[float],
    matrix_shape: tuple[int, int],
    options: SpectralOptions | AnalysisConfig | None = None,
    *,
    truncated: bool = True,
) -> dict[str, Any]:
    """Analyze an externally computed full or top-k singular-value spectrum."""
    resolved = resolve_options(options)
    if len(matrix_shape) != 2 or min(matrix_shape) <= 0:
        raise SpectralInputError("matrix_shape must contain two positive dimensions")
    values = torch.as_tensor(singular_values, dtype=torch.float32).flatten()
    full_size = min(matrix_shape)
    if not len(values) or len(values) > full_size:
        raise SpectralInputError("spectrum length must be between 1 and min(matrix_shape)")
    if not bool(torch.isfinite(values).all()) or bool((values < 0).any()):
        return _invalid_result(matrix_shape, "invalid_spectrum")
    if len(values) > 1 and bool((values[:-1] < values[1:]).any()):
        raise SpectralInputError("singular values must be sorted in non-increasing order")
    if not truncated and len(values) != full_size:
        raise SpectralInputError("a full spectrum must contain min(matrix_shape) values")
    result = _spectrum_metrics(values, matrix_shape, resolved, truncated=truncated)
    result.update(
        {
            "row_norm_stats": None,
            "col_norm_stats": None,
            "column_stats": None,
            "row_value_stats": None,
            "col_value_stats": None,
            "coherence": None,
            "singular_vectors": None,
        }
    )
    return result
