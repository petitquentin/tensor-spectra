"""Mean-offset diagnostics of token-row matrices: column mean, projection bias, centered spectrum.

For ``A`` of shape ``[L, C]`` (tokens x channels) with column mean ``mu = A^T 1 / L``, the
rank-one mean component ``1 mu^T`` has norm ``sqrt(L) ||mu||`` and ``sigma_1 >= sqrt(L) ||mu||``
(take the unit vector ``1 / sqrt(L)`` in the variational definition of ``sigma_1``). When
``mean_to_sigma1`` is close to 1 and ``u_1`` is close to ``1 / sqrt(L)``, the leading singular
direction is the offset. When the model adds a bias ``b`` to every row (pre-RoPE keys, values),
``mu = b + W h_bar``: ``bias.residual_mean_norm = ||mu - b||`` measures the part of the offset
that comes from the mean input ``h_bar`` (anisotropy) rather than from the bias.

Weight matrices ``W`` (``[out_dim, in_dim]``, output ``W x + b``) get the size of their output
bias ``b`` instead: ``||b||`` against ``sigma_1(W)`` and ``||W||_F``, and its alignment with the
leading output direction ``u_1``. The bias of a key head is the ``b`` behind the key offset
above (``sigma_1(K) >= sqrt(L) ||mu||`` with ``mu = b + W h_bar``).
"""

from __future__ import annotations

import math
from typing import Any

import torch

from tensor_spectra.config import TensorSpectraConfig
from tensor_spectra.extraction import MatrixRecord, TargetBundle
from tensor_spectra.spectral import SpectralOptions, analyze_matrices
from tensor_spectra.spectral.decomposition import Decomposition, DecompositionCache, as_float64

from .compose import composition_skip_reason

# Upper bound on the float32 centered copies analyzed at once.
_CENTERED_BATCH_BYTES = 512 * 2**20
# Keys of the spectral metrics kept for centered matrices (spectrum-derived only).
_CENTERED_KEYS = (
    "shape",
    "valid",
    "issues",
    "spectrum",
    "singular_values",
    "norms",
    "rank",
    "energy_rank",
    "condition_number",
    "rank_deficient",
    "decay",
    "sigma_ratios",
)


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator > 0 else None


def _cosine(first: torch.Tensor, second: torch.Tensor) -> float | None:
    """Absolute cosine (singular vectors have no sign), ``None`` for a zero vector."""
    norms = float(torch.linalg.vector_norm(first) * torch.linalg.vector_norm(second))
    return abs(float(first @ second)) / norms if norms > 0 else None


def offset_diagnostics(
    record: MatrixRecord, decomposition: Decomposition, bias: torch.Tensor | None
) -> dict[str, Any]:
    """Offset diagnostics of one record from its float64 leading decomposition (rank >= 1)."""
    value = as_float64(record.matrix)
    rows = int(value.shape[0])
    mean = value.mean(dim=0)
    mean_norm = float(torch.linalg.vector_norm(mean))
    root = math.sqrt(rows)
    left, singular_values, right_h = decomposition
    sigma1 = float(singular_values[0]) if len(singular_values) else 0.0
    energy = float(torch.linalg.matrix_norm(value) ** 2)
    has_vectors = left.shape[1] > 0 and sigma1 > 0
    result: dict[str, Any] = {
        "rows": rows,
        "column_mean_norm": mean_norm,
        "sqrt_rows_mean_norm": root * mean_norm,
        "mean_to_sigma1": _ratio(root * mean_norm, sigma1),
        "mean_energy_fraction": _ratio(rows * mean_norm**2, energy),
        "cos_u1_ones": _cosine(left[:, 0], torch.ones_like(left[:, 0])) if has_vectors else None,
        "cos_v1_mean": _cosine(right_h[0], mean) if has_vectors else None,
    }
    if bias is None:
        result["bias"] = None
        result["bias_reason"] = (
            "no constant bias is known for these rows: the projection has no bias, a "
            "normalization follows it, or the target does not capture one"
        )
    elif record.flags.get("rope_applied"):
        result["bias"] = None
        result["bias_reason"] = (
            "RoPE rotates the bias differently at each position: capture pre-RoPE keys "
            "(targets.kv_cache.source: hooks, rope: pre) to compare it with the column mean"
        )
    else:
        offset = bias.detach().to(device="cpu", dtype=torch.float64)
        bias_norm = float(torch.linalg.vector_norm(offset))
        result["bias"] = {
            "norm": bias_norm,
            "sqrt_rows_norm": root * bias_norm,
            "to_sigma1": _ratio(root * bias_norm, sigma1),
            "cos_mean": _cosine(mean, offset),
            "residual_mean_norm": float(torch.linalg.vector_norm(mean - offset)),
            "cos_v1": _cosine(right_h[0], offset) if has_vectors else None,
        }
    return result


def weight_bias_diagnostics(
    record: MatrixRecord, decomposition: Decomposition, bias: torch.Tensor | None
) -> dict[str, Any]:
    """Output-bias diagnostics of one weight record ``[out_dim, in_dim]``."""
    if bias is None:
        return {
            "bias": None,
            "bias_reason": (
                "the projection has no output bias, or its bias belongs to no single head "
                "(per-head o_proj blocks share one output bias)"
            ),
        }
    value = as_float64(record.matrix)
    offset = bias.detach().to(device="cpu", dtype=torch.float64)
    left, singular_values, _ = decomposition
    sigma1 = float(singular_values[0]) if len(singular_values) else 0.0
    norm = float(torch.linalg.vector_norm(offset))
    return {
        "bias": {
            "norm": norm,
            "to_sigma1": _ratio(norm, sigma1),
            "to_frobenius": _ratio(norm, float(torch.linalg.matrix_norm(value))),
            "cos_u1": _cosine(left[:, 0], offset) if left.shape[1] > 0 and sigma1 > 0 else None,
        }
    }


def _centered_spectra(
    records: list[MatrixRecord], options: SpectralOptions, verbosity: str
) -> list[dict[str, Any]]:
    """Spectrum-derived metrics of every ``A - 1 mu^T``, a bounded batch of copies at a time."""
    results: list[dict[str, Any]] = []
    start = 0
    while start < len(records):
        size = records[start].matrix.numel() * 4
        count = max(1, _CENTERED_BATCH_BYTES // max(size, 1))
        chunk = records[start : start + count]
        # Center in float64: in float32, A - mean leaves rounding of order eps * |A| in the
        # removed direction, which shows up as a spurious singular value when the mean dominates.
        centered = [
            (value - value.mean(dim=0, keepdim=True)).to(torch.float32)
            for value in (as_float64(record.matrix) for record in chunk)
        ]
        for metrics in analyze_matrices(centered, options):
            kept = {key: metrics[key] for key in _CENTERED_KEYS if key in metrics}
            if verbosity == "summary":
                kept.pop("singular_values", None)
            results.append(kept)
        start += count
    return results


def attach_offset_diagnostics(
    bundle: TargetBundle,
    records: list[MatrixRecord],
    spectra: list[dict[str, Any]],
    config: TensorSpectraConfig,
    options: SpectralOptions,
    decompositions: DecompositionCache,
) -> None:
    """Add ``offset`` (and ``centered_spectrum``) blocks to the spectral metrics of each record.

    Targets whose rows are tokens get the column-mean diagnostics; weight targets (rows are
    output dimensions) get their output-bias diagnostics; attention probabilities get none.
    """
    if not config.analysis.offset.enabled:
        return
    if bundle.records[0].axes["rows"] == "out_dim":
        biases = bundle.output_biases or {}
        for record, metrics in zip(records, spectra, strict=True):
            metrics["offset"] = weight_bias_diagnostics(
                record,
                decompositions.get(record.matrix, 1),
                biases.get((record.layer, record.unit)),
            )
        return
    if composition_skip_reason(bundle) is not None:
        return
    offsets = bundle.offsets or {}
    for record, metrics in zip(records, spectra, strict=True):
        metrics["offset"] = offset_diagnostics(
            record,
            decompositions.get(record.matrix, 1),
            offsets.get((record.layer, record.unit)),
        )
    if config.analysis.offset.centered_spectrum:
        for metrics, centered in zip(
            spectra,
            _centered_spectra(records, options, config.output.verbosity),
            strict=True,
        ):
            metrics["centered_spectrum"] = centered
