"""Pure fp32 thin-SVD spectral and numerical analysis, batched over same-shape matrices.

``analyze_matrices`` stacks matrices that share a shape and device into ``[N, R, C]`` batches
and computes every metric with batched tensor ops, transferring results to Python once per
batch. Matrices given a float64 decomposition (shared with other stages) skip the fp32 SVD.
``analyze_matrix``, ``analyze_spectrum`` and ``analyze_truncated`` (top-k spectrum of a known
matrix, with exact row/column statistics) are the single-matrix entry points.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import torch

from tensor_spectra.config import AnalysisConfig
from tensor_spectra.results import SpectralMetrics
from tensor_spectra.spectral.decomposition import Decomposition
from tensor_spectra.spectral.options import SpectralOptions, resolve_options

OUTLIER_IQR_MULTIPLIER = 1.5
# Upper bound on the float32 bytes stacked into one [N, R, C] batch.
_BATCH_BYTES = 256 * 2**20
_QUANTILE_MAX_ELEMENTS = 2**24  # torch.quantile input-size limit
# Batched LAPACK SVD on a multi-core CPU beats batched cuSOLVER for per-head matrices
# (measured up to 2048 x 512); keep the SVD on the accelerator only for large matrices.
_ACCELERATOR_SVD_MIN_DIM = 1024

MatrixLike = torch.Tensor | np.ndarray | Sequence[Sequence[float]]

_TRUNCATED_STATUS = {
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


class SpectralInputError(ValueError):
    """Raised for malformed matrix or spectrum inputs."""


def _matrix_tensor(matrix: MatrixLike) -> torch.Tensor:
    try:
        tensor = torch.as_tensor(matrix)
    except (TypeError, ValueError) as exc:
        raise SpectralInputError("matrix must be convertible to a numeric tensor") from exc
    if tensor.ndim != 2 or tensor.shape[0] == 0 or tensor.shape[1] == 0:
        raise SpectralInputError("matrix must be non-empty and two-dimensional")
    if tensor.is_complex():
        raise SpectralInputError("complex matrices are not supported")
    return tensor.detach().to(dtype=torch.float32)


def _key(value: float) -> str:
    return format(value, "g")


def _row_quantile(values: torch.Tensor, q: float | torch.Tensor) -> torch.Tensor:
    """Quantile along dim 1 of ``[N, M]``, chunked to respect torch.quantile limits."""
    rows_per_chunk = max(1, _QUANTILE_MAX_ELEMENTS // max(values.shape[1], 1))
    return torch.cat(
        [torch.quantile(chunk, q, dim=1) for chunk in torch.split(values, rows_per_chunk)]
    )


def _distribution_effective_rank(weights: torch.Tensor) -> torch.Tensor:
    """exp(entropy) of each row of non-negative ``weights`` ``[N, k]`` (0 for empty rows)."""
    total = weights.sum(dim=1, keepdim=True)
    safe_total = torch.where(total > 0, total, torch.ones_like(total))
    probabilities = weights / safe_total
    terms = torch.where(
        probabilities > 0,
        probabilities * probabilities.clamp_min(torch.finfo(weights.dtype).tiny).log(),
        torch.zeros_like(probabilities),
    )
    effective = (-terms.sum(dim=1)).exp()
    return torch.where(total.squeeze(1) > 0, effective, torch.zeros_like(effective))


def _energy_ranks(cleaned: torch.Tensor, thresholds: tuple[float, ...]) -> torch.Tensor:
    """``[N, len(thresholds)]`` smallest ranks whose cumulative energy reaches each threshold."""
    squared = cleaned.square()
    total = squared.sum(dim=1, keepdim=True)
    safe_total = torch.where(total > 0, total, torch.ones_like(total))
    cumulative = (squared.cumsum(dim=1) / safe_total).contiguous()
    targets = torch.tensor(thresholds, dtype=cumulative.dtype, device=cumulative.device)
    ranks = torch.searchsorted(cumulative, targets.expand(len(cumulative), -1).contiguous()) + 1
    return torch.where(total > 0, ranks, torch.zeros_like(ranks))


def _decay_fit(
    values: np.ndarray,
    decay_type: str,
    index_range: tuple[int, int | None],
) -> dict[str, Any]:
    values = values.astype(np.float64)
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


def _spectrum_metrics(
    singular_values: torch.Tensor,
    shape: tuple[int, int],
    options: SpectralOptions,
    *,
    truncated: bool,
) -> list[dict[str, Any]]:
    """Spectrum-derived metrics for each row of ``singular_values`` ``[N, k]`` (descending)."""
    eps = torch.finfo(torch.float32).eps
    spectral = singular_values[:, 0]
    tolerance = eps * max(shape) * spectral
    cleaned = torch.where(
        singular_values > tolerance.unsqueeze(1), singular_values, torch.zeros_like(singular_values)
    )
    frobenius = torch.linalg.vector_norm(singular_values, dim=1)
    nuclear = singular_values.sum(dim=1)
    algebraic = (cleaned > 0).sum(dim=1)
    smallest = singular_values[:, -1]
    numerical = torch.stack(
        [
            (singular_values > (relative * spectral).unsqueeze(1)).sum(dim=1)
            for relative in options.numerical_rank_tol_rel
        ],
        dim=1,
    )
    host = {
        "spectral": spectral.tolist(),
        "frobenius": frobenius.tolist(),
        "nuclear": nuclear.tolist(),
        "algebraic": algebraic.tolist(),
        "smallest": smallest.tolist(),
        "effective": _distribution_effective_rank(singular_values).tolist(),
        "effective_squared": _distribution_effective_rank(singular_values.square()).tolist(),
        "numerical": numerical.tolist(),
        "energy": _energy_ranks(cleaned, options.energy_thresholds).tolist(),
        "values": singular_values.detach().cpu().tolist(),
        "cleaned": cleaned.detach().cpu().numpy(),
    }
    full_size = min(shape)
    results: list[dict[str, Any]] = []
    for index in range(len(singular_values)):
        top = host["spectral"][index]
        fro = host["frobenius"][index]
        rank = host["algebraic"][index]
        smallest_value = host["smallest"][index]
        # sigma_1 / sigma_min from the computed spectrum, even below the rank tolerance: that
        # tolerance (eps * max(R, C) * sigma_1) grows with the token count, so at 16k tokens
        # every kappa above ~500 would otherwise read as infinite. rank_deficient tells when
        # sigma_min is below it (kappa then exceeds what the float32 spectrum resolves).
        condition = top / smallest_value if smallest_value > 0 else math.inf
        rank_deficient = (
            rank < full_size if not truncated else (rank < len(host["values"][index]) or None)
        )
        result: dict[str, Any] = {
            "shape": list(shape),
            "analysis_dtype": "float32",
            "valid": True,
            "issues": ["zero_matrix"] if top == 0 else [],
            "spectrum": f"truncated@{singular_values.shape[1]}" if truncated else "full",
            "singular_values": host["values"][index],
            "norms": {"frobenius": fro, "spectral": top, "nuclear": host["nuclear"][index]},
            "rank": {
                "algebraic": rank,
                "stable": fro**2 / top**2 if top > 0 else 0.0,
                "effective_entropy": host["effective"][index],
                "effective_entropy_squared": host["effective_squared"][index],
                "numerical": {
                    _key(relative): host["numerical"][index][position] if top > 0 else 0
                    for position, relative in enumerate(options.numerical_rank_tol_rel)
                },
            },
            "energy_rank": {
                _key(threshold): host["energy"][index][position]
                for position, threshold in enumerate(options.energy_thresholds)
            },
            "condition_number": condition,
            "rank_deficient": rank_deficient,
            "decay": _decay_fit(
                host["cleaned"][index], options.decay_type, options.decay_index_range
            ),
        }
        if options.sigma_ratios:
            values = host["values"][index]
            result["sigma_ratios"] = {
                str(position): (
                    None
                    if position > len(values)
                    else top / values[position - 1]
                    if values[position - 1] > 0
                    else math.inf
                )
                for position in options.sigma_ratios
            }
        if truncated:
            result["metric_status"] = dict(_TRUNCATED_STATUS)
        results.append(result)
    return results


def _norm_summaries(values: torch.Tensor) -> list[dict[str, float]]:
    maxima = values.amax(dim=1).tolist()
    means = values.mean(dim=1).tolist()
    p50 = _row_quantile(values, 0.50).tolist()
    p99 = _row_quantile(values, 0.99).tolist()
    return [
        {"max": maxima[index], "mean": means[index], "p50": p50[index], "p99": p99[index]}
        for index in range(len(values))
    ]


def _column_norm_summaries(batch: torch.Tensor) -> list[dict[str, float | int]]:
    column_norms = torch.linalg.vector_norm(batch, dim=1)
    summaries = _norm_summaries(column_norms)
    q1 = _row_quantile(column_norms, 0.25)
    q3 = _row_quantile(column_norms, 0.75)
    threshold = q3 + OUTLIER_IQR_MULTIPLIER * (q3 - q1)
    counts = (column_norms > threshold.unsqueeze(1)).sum(dim=1).tolist()
    thresholds = threshold.tolist()
    return [
        {**summary, "outlier_count": counts[index], "outlier_threshold": thresholds[index]}
        for index, summary in enumerate(summaries)
    ]


def _column_statistics(batch: torch.Tensor) -> list[dict[str, torch.Tensor]]:
    # Tensors, like the per-axis value statistics, so that results written with an NPZ
    # sidecar keep these per-column vectors out of the JSON (2048 columns x every unit).
    dynamic_range = (batch.amax(dim=1) - batch.amin(dim=1)).cpu()
    centered = batch - batch.mean(dim=1, keepdim=True)
    second_moment = centered.square().mean(dim=1)
    fourth_moment = centered.pow(4).mean(dim=1)
    safe_second = torch.where(second_moment > 0, second_moment, torch.ones_like(second_moment))
    excess_kurtosis = torch.where(
        second_moment > 0,
        fourth_moment / safe_second.square() - 3,
        torch.zeros_like(second_moment),
    ).cpu()
    return [
        {"dynamic_range": dynamic_range[index], "excess_kurtosis": excess_kurtosis[index]}
        for index in range(len(batch))
    ]


def _axis_value_statistics(batch: torch.Tensor, dim: int) -> list[dict[str, torch.Tensor]]:
    """Per-row (``dim=2``) or per-column (``dim=1``) value statistics of ``[N, R, C]``."""
    moved = batch.movedim(dim, -1)
    flat = moved.reshape(-1, moved.shape[-1])
    q25 = _row_quantile(flat, 0.25).reshape(moved.shape[:-1])
    q75 = _row_quantile(flat, 0.75).reshape(moved.shape[:-1])
    stats = {
        "min": batch.amin(dim=dim),
        "max": batch.amax(dim=dim),
        "positive_count": (batch > 0).sum(dim=dim),
        "negative_count": (batch < 0).sum(dim=dim),
        "zero_count": (batch == 0).sum(dim=dim),
        "mean": batch.mean(dim=dim),
        "median": batch.median(dim=dim).values,
        "variance": batch.var(dim=dim, unbiased=False),
        "std": batch.std(dim=dim, unbiased=False),
        "q25": q25,
        "q75": q75,
    }
    host = {name: value.detach().cpu() for name, value in stats.items()}
    # Clone per-matrix slices so results do not keep the whole batch storage alive.
    return [
        {name: value[index].clone() for name, value in host.items()} for index in range(len(batch))
    ]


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
        "rank_deficient": None,
        "decay": None,
        "row_norm_stats": None,
        "col_norm_stats": None,
        "column_stats": None,
        "row_value_stats": None,
        "col_value_stats": None,
        "coherence": None,
        "singular_vectors": None,
    }


def _analyze_batch(
    batch: torch.Tensor,
    options: SpectralOptions,
    decompositions: Sequence[Decomposition] | None = None,
) -> list[dict[str, Any]]:
    """Analyze finite matrices stacked as ``[N, R, C]``.

    With ``decompositions`` (float64 ``(U[:, :k], s, Vh[:k])`` per matrix, ``k`` at least
    ``top_k_vectors`` when vectors are requested) no SVD is computed: the spectrum and
    singular vectors are those values rounded to float32.
    """
    shape = (batch.shape[1], batch.shape[2])
    left: Sequence[torch.Tensor] | torch.Tensor | None
    right_h: Sequence[torch.Tensor] | torch.Tensor | None
    if decompositions is not None:
        singular_values = torch.stack([item[1] for item in decompositions]).to(torch.float32)
        left = right_h = None
        if options.compute_singular_vectors:
            left = [item[0].to(torch.float32) for item in decompositions]
            right_h = [item[2].to(torch.float32) for item in decompositions]
    else:
        # Small matrices are faster on CPU; MPS has no SVD kernel (aten::_linalg_svd).
        on_accelerator = min(shape) >= _ACCELERATOR_SVD_MIN_DIM and batch.device.type != "mps"
        svd_input = batch if on_accelerator else batch.cpu()
        if options.compute_singular_vectors:
            left, singular_values, right_h = torch.linalg.svd(svd_input, full_matrices=False)
        else:
            singular_values = torch.linalg.svdvals(svd_input)
            left = right_h = None
    results = _spectrum_metrics(singular_values, shape, options, truncated=False)
    if decompositions is not None:
        for result in results:
            result["analysis_dtype"] = "float64"

    for result, statistics in zip(results, _structural_statistics(batch, options), strict=True):
        result.update(statistics)
    for index, result in enumerate(results):
        if left is None or right_h is None:
            result["coherence"] = None
            result["singular_vectors"] = None
        else:
            _attach_vectors(result, left[index], right_h[index], options, shape[0])
    return results


def _structural_statistics(batch: torch.Tensor, options: SpectralOptions) -> list[dict[str, Any]]:
    """Row/column norm and value statistics of ``[N, R, C]`` matrices (exact, SVD-free)."""
    row_norms = (
        _norm_summaries(torch.linalg.vector_norm(batch, dim=2))
        if options.per_row_norms
        else [None] * len(batch)
    )
    if options.per_col_norms:
        col_norms: list[Any] = _column_norm_summaries(batch)
        column_stats: list[Any] = _column_statistics(batch)
    else:
        col_norms = column_stats = [None] * len(batch)
    row_values = (
        _axis_value_statistics(batch, dim=2) if options.per_row_value_stats else [None] * len(batch)
    )
    col_values = (
        _axis_value_statistics(batch, dim=1) if options.per_col_value_stats else [None] * len(batch)
    )
    return [
        {
            "row_norm_stats": row_norms[index],
            "col_norm_stats": col_norms[index],
            "column_stats": column_stats[index],
            "row_value_stats": row_values[index],
            "col_value_stats": col_values[index],
        }
        for index in range(len(batch))
    ]


def _attach_vectors(
    result: dict[str, Any],
    left: torch.Tensor,
    right_h: torch.Tensor,
    options: SpectralOptions,
    rows: int,
) -> None:
    """Add coherence and the top ``top_k_vectors`` singular vectors to a valid result."""
    algebraic_rank = result["rank"]["algebraic"]
    vector_count = min(options.top_k_vectors, algebraic_rank, left.shape[1])
    top_left = left[:, :vector_count].clone()
    top_right = right_h[:vector_count, :].transpose(0, 1).clone()
    if algebraic_rank == 0:
        coherence, coherence_k = 0.0, 0
    else:
        coherence_k = min(vector_count, algebraic_rank)
        leverage = top_left[:, :coherence_k].square().sum(dim=1)
        coherence = float(rows / coherence_k * leverage.max().item())
    result["coherence"] = {"value": coherence, "k": coherence_k}
    result["singular_vectors"] = {"left": top_left.detach(), "right": top_right.detach()}


def analyze_matrices(
    matrices: Sequence[MatrixLike],
    options: SpectralOptions | AnalysisConfig | None = None,
    decompositions: Sequence[Decomposition | None] | None = None,
) -> list[SpectralMetrics]:
    """Analyze many matrices, batching those that share a shape and device.

    Results are returned in input order and are identical in content to calling
    :func:`analyze_matrix` on each matrix. ``decompositions`` optionally gives, per matrix,
    a float64 decomposition already computed for another stage (see
    :func:`tensor_spectra.spectral.decomposition.leading_svd64`); those matrices skip the
    fp32 SVD and report ``analysis_dtype: float64``.
    """
    resolved = resolve_options(options)
    tensors = [_matrix_tensor(matrix) for matrix in matrices]
    if decompositions is not None and len(decompositions) != len(tensors):
        raise SpectralInputError("decompositions must hold one entry (or None) per matrix")
    shared = list(decompositions) if decompositions is not None else [None] * len(tensors)
    results: list[dict[str, Any] | None] = [None] * len(tensors)
    groups: dict[tuple[tuple[int, int], str, bool], list[int]] = defaultdict(list)
    for index, tensor in enumerate(tensors):
        key = ((tensor.shape[0], tensor.shape[1]), str(tensor.device), shared[index] is not None)
        groups[key].append(index)

    for (shape, _device, _shared), indices in groups.items():
        per_batch = max(1, _BATCH_BYTES // (shape[0] * shape[1] * 4))
        for start in range(0, len(indices), per_batch):
            chunk = indices[start : start + per_batch]
            batch = torch.stack([tensors[index] for index in chunk])
            finite = torch.isfinite(batch).flatten(1).all(dim=1).tolist()
            for index, is_finite in zip(chunk, finite, strict=True):
                if not is_finite:
                    results[index] = _invalid_result(shape, "non_finite_input")
            valid = [index for index, is_finite in zip(chunk, finite, strict=True) if is_finite]
            if not valid:
                continue
            valid_batch = batch if len(valid) == len(chunk) else batch[torch.tensor(finite)]
            given = [shared[index] for index in valid]
            batch_decompositions = None if given[0] is None else cast(list[Decomposition], given)
            analyzed = _analyze_batch(valid_batch, resolved, batch_decompositions)
            for index, result in zip(valid, analyzed, strict=True):
                results[index] = result
    return [cast(SpectralMetrics, result) for result in results if result is not None]


def analyze_matrix(
    matrix: MatrixLike,
    options: SpectralOptions | AnalysisConfig | None = None,
) -> SpectralMetrics:
    """Analyze one matrix with an fp32 economy SVD and no I/O or global state."""
    return analyze_matrices([matrix], options)[0]


def analyze_spectrum(
    singular_values: torch.Tensor | np.ndarray | Sequence[float],
    matrix_shape: tuple[int, int],
    options: SpectralOptions | AnalysisConfig | None = None,
    *,
    truncated: bool = True,
) -> SpectralMetrics:
    """Analyze an externally computed full or top-k singular-value spectrum."""
    resolved = resolve_options(options)
    if len(matrix_shape) != 2 or min(matrix_shape) <= 0:
        raise SpectralInputError("matrix_shape must contain two positive dimensions")
    values = torch.as_tensor(singular_values, dtype=torch.float32).flatten()
    full_size = min(matrix_shape)
    if not len(values) or len(values) > full_size:
        raise SpectralInputError("spectrum length must be between 1 and min(matrix_shape)")
    if not bool(torch.isfinite(values).all()) or bool((values < 0).any()):
        return cast(SpectralMetrics, _invalid_result(matrix_shape, "invalid_spectrum"))
    if len(values) > 1 and bool((values[:-1] < values[1:]).any()):
        raise SpectralInputError("singular values must be sorted in non-increasing order")
    if not truncated and len(values) != full_size:
        raise SpectralInputError("a full spectrum must contain min(matrix_shape) values")
    result = _spectrum_metrics(
        values.unsqueeze(0), tuple(matrix_shape), resolved, truncated=truncated
    )[0]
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
    return cast(SpectralMetrics, result)


def analyze_truncated(
    matrix: MatrixLike,
    singular_values: torch.Tensor | np.ndarray | Sequence[float],
    options: SpectralOptions | AnalysisConfig | None = None,
    *,
    left: torch.Tensor | None = None,
    right_h: torch.Tensor | None = None,
) -> SpectralMetrics:
    """Analyze a matrix from its externally computed top-k spectrum (e.g. a randomized SVD).

    Spectrum metrics are those of :func:`analyze_spectrum` with ``truncated=True``; the
    row/column statistics are computed exactly from ``matrix``; coherence and singular
    vectors come from the given leading vectors (``left [R, k]``, ``right_h [k, C]``).
    """
    resolved = resolve_options(options)
    tensor = _matrix_tensor(matrix)
    shape = (tensor.shape[0], tensor.shape[1])
    if not bool(torch.isfinite(tensor).all()):
        return cast(SpectralMetrics, _invalid_result(shape, "non_finite_input"))
    result = cast(dict[str, Any], analyze_spectrum(singular_values, shape, resolved))
    if not result["valid"]:
        return cast(SpectralMetrics, result)
    result.update(_structural_statistics(tensor.unsqueeze(0), resolved)[0])
    if resolved.compute_singular_vectors and left is not None and right_h is not None:
        _attach_vectors(
            result, left.to(torch.float32), right_h.to(torch.float32), resolved, shape[0]
        )
    return cast(SpectralMetrics, result)
