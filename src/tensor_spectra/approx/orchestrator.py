"""Apply reconstruction approximation curves to normalized target bundles."""

from __future__ import annotations

from typing import Any

import numpy as np

from tensor_spectra.approx.calibration import CalibrationProvider
from tensor_spectra.approx.combined import (
    FactorQuantization,
    combined_pareto,
    shared_operating_points,
)
from tensor_spectra.approx.low_rank import (
    center_columns,
    centered_low_rank_curve,
    low_rank_curve,
    resolve_ranks,
    weighted_low_rank_curve,
)
from tensor_spectra.approx.quant import quantization_curve
from tensor_spectra.config import TensorSpectraConfig
from tensor_spectra.extraction import TargetBundle
from tensor_spectra.spectral.decomposition import DecompositionCache, leading_svd64


def _mean_curve(records: list[dict[str, Any]], section: str, key: str) -> list[float | None]:
    curves = [record[section].get(key) for record in records]
    available = [curve for curve in curves if isinstance(curve, list)]
    if not available:
        return []
    length = len(available[0])
    result: list[float | None] = []
    for index in range(length):
        values = [curve[index] for curve in available if curve[index] is not None]
        result.append(float(np.mean(values)) if values else None)
    return result


def _whitening_plan(
    bundle: TargetBundle, config: TensorSpectraConfig, calibration: CalibrationProvider | None
) -> tuple[CalibrationProvider | None, dict[str, Any] | None]:
    """Provider to whiten with, or the reason this target gets no whitened curve."""
    if not config.approximation.low_rank.whiten:
        return None, None
    if bundle.target not in config.whitened_targets():
        reason = "no input-weighted norm is defined for this target"
    elif calibration is None:
        reason = "no calibration data was provided"
    else:
        reason = calibration.unavailable_reason(bundle.target)
    if reason is not None:
        return None, {"enabled": False, "reason": reason}
    return calibration, None


def _factor_options(config: TensorSpectraConfig) -> tuple[Any, Any, bool]:
    """Left/right factor quantization (``None`` when neither is customized), and whether the
    two factors share each bit width (neither sets ``bits``)."""
    quantization = config.approximation.quantization
    combined = config.approximation.combined

    def build(overrides: Any) -> FactorQuantization:
        return FactorQuantization(
            tuple(sorted(set(overrides.bits or quantization.bits))),
            overrides.scheme or quantization.scheme,
            overrides.granularity or quantization.granularity,
            overrides.group_size or quantization.group_size,
            quantization.clip_percentile,
        )

    customized = [
        side.model_dump(exclude_none=True) != {} for side in (combined.left, combined.right)
    ]
    if not any(customized):
        return None, None, True
    return (
        build(combined.left),
        build(combined.right),
        (combined.left.bits is None and combined.right.bits is None),
    )


def approximation_skip_reason(target: str, config: TensorSpectraConfig) -> str | None:
    """Why approximation curves are not computed for ``target``, or ``None`` if they are."""
    if not config.approximation.enabled:
        return "approximation.enabled is false"
    if config.approximation.targets is not None and target not in config.approximation.targets:
        return "target is excluded by approximation.targets"
    return None


def analyze_bundle_approximation(
    bundle: TargetBundle,
    config: TensorSpectraConfig,
    calibration: CalibrationProvider | None = None,
    decompositions: DecompositionCache | None = None,
) -> dict[str, Any]:
    """Compute per-record curves and target means without target-specific assumptions.

    With ``approximation.low_rank.whiten``, ``calibration`` supplies the input weighting of
    each record (see :mod:`tensor_spectra.approx.calibration`); the raw curve is always kept.
    ``decompositions`` may hold decompositions already computed by another stage (e.g.
    cross-layer analysis); each record's entry is dropped once its curves are computed.
    """
    skip_reason = approximation_skip_reason(bundle.target, config)
    if skip_reason is not None:
        return {"enabled": False, "reason": skip_reason}
    low_rank_config = config.approximation.low_rank
    quantization_config = config.approximation.quantization
    combined_config = config.approximation.combined
    provider, skipped_whitening = _whitening_plan(bundle, config, calibration)
    cache = decompositions if decompositions is not None else DecompositionCache()
    center = config.approximation.center == "column"
    left_factor, right_factor, paired_bits = _factor_options(config)
    records: list[dict[str, Any]] = []
    for record in bundle.records:
        # Every curve reads the singular values and at most max(ranks) leading vectors.
        shape = (int(record.matrix.shape[0]), int(record.matrix.shape[1]))
        max_rank = max(resolve_ranks(low_rank_config.ranks, shape))
        decomposition = cache.get(record.matrix, 0 if center else max_rank)
        cache.discard(record.matrix)
        if center:
            # Curves approximate A - 1 mu^T: they share its decomposition instead of A's.
            spectral_norm = float(decomposition[1][0])
            decomposition = leading_svd64(center_columns(record.matrix)[0], max_rank)
            low_rank = centered_low_rank_curve(
                record.matrix,
                low_rank_config.ranks,
                error_norms=low_rank_config.error_norms,
                per_row_error=low_rank_config.per_row_error,
                decomposition=decomposition,
                spectral_norm=spectral_norm,
            )
        else:
            low_rank = low_rank_curve(
                record.matrix,
                low_rank_config.ranks,
                error_norms=low_rank_config.error_norms,
                per_row_error=low_rank_config.per_row_error,
                decomposition=decomposition,
            )
        if provider is not None:
            weighting = provider.get(record)
            low_rank["whitening"] = {
                "enabled": True,
                "source": weighting.source,
                "side": weighting.side,
                "sample_count": weighting.sample_count,
                **weighted_low_rank_curve(
                    weighting.weighted,
                    tuple(record.matrix.shape),
                    low_rank_config.ranks,
                    error_norms=low_rank_config.error_norms,
                ),
            }
        elif skipped_whitening is not None:
            low_rank["whitening"] = dict(skipped_whitening)
        quantization = quantization_curve(
            record.matrix,
            quantization_config.bits,
            scheme=quantization_config.scheme,
            granularity=quantization_config.granularity,
            group_size=quantization_config.group_size,
            clip_percentile=quantization_config.clip_percentile,
            center=center,
        )
        combined = (
            combined_pareto(
                record.matrix,
                low_rank_config.ranks,
                quantization_config.bits,
                combined_config.budgets_bits_per_value,
                scheme=quantization_config.scheme,
                granularity=quantization_config.granularity,
                group_size=quantization_config.group_size,
                clip_percentile=quantization_config.clip_percentile,
                decomposition=decomposition,
                factorization=combined_config.factorization,
                left=left_factor,
                right=right_factor,
                paired_bits=paired_bits,
                center=center,
                occupied_levels=combined_config.occupied_levels,
            )
            if combined_config.enabled
            else {"enabled": False}
        )
        records.append(
            {
                "layer": record.layer,
                "unit": record.unit,
                "axes": dict(record.axes),
                "low_rank": low_rank,
                "quantization": quantization,
                "combined": combined,
            }
        )
    first = records[0]
    low_rank_aggregate: dict[str, Any] = {
        "ranks": first["low_rank"]["ranks"],
        "k_0.95_mean": float(np.mean([item["low_rank"]["k_0.95"] for item in records])),
    }
    if center:
        low_rank_aggregate["centered"] = True
    for key in ("frobenius_error", "spectral_error", "energy_retained"):
        curve = _mean_curve(records, "low_rank", key)
        if curve:
            low_rank_aggregate[key] = curve
    if provider is not None:
        whitened = [{"whitening": item["low_rank"]["whitening"]} for item in records]
        low_rank_aggregate["whitening"] = {
            "enabled": True,
            "source": first["low_rank"]["whitening"]["source"],
            "side": first["low_rank"]["whitening"]["side"],
            "k_0.95_mean": float(np.mean([item["whitening"]["k_0.95"] for item in whitened])),
            **{
                key: curve
                for key in ("frobenius_error", "spectral_error", "energy_retained")
                if (curve := _mean_curve(whitened, "whitening", key))
            },
        }
        if provider.sample is not None:
            low_rank_aggregate["whitening"]["calibration_sample"] = dict(provider.sample)
    elif skipped_whitening is not None:
        low_rank_aggregate["whitening"] = dict(skipped_whitening)
    quantization_aggregate = {
        "bits": first["quantization"]["bits"],
        "scheme": quantization_config.scheme,
        "granularity": quantization_config.granularity,
        "frobenius_error": _mean_curve(records, "quantization", "frobenius_error"),
        "mse": _mean_curve(records, "quantization", "mse"),
        "sqnr_db": _mean_curve(records, "quantization", "sqnr_db"),
    }
    if center:
        quantization_aggregate["centered"] = True
    if combined_config.enabled:
        # best_error: each matrix at its own best point; shared: one (rank, bits) for all,
        # chosen on the aggregate surface (per-matrix choices stay in records[].combined).
        combined_aggregate: dict[str, Any] = {
            "budgets_bits_per_value": first["combined"]["budgets_bits_per_value"],
            "best_error": _mean_curve(records, "combined", "best_error"),
            "shared": shared_operating_points(
                [item["combined"] for item in records], combined_config.budgets_bits_per_value
            ),
        }
        if "factors" in first["combined"]:
            combined_aggregate["factors"] = first["combined"]["factors"]
    else:
        combined_aggregate = {"enabled": False}
    return {
        "enabled": True,
        "low_rank": low_rank_aggregate,
        "quantization": quantization_aggregate,
        "combined": combined_aggregate,
        "attention_aware": {"enabled": False, "reason": "computed jointly across Q/K/V"},
        "records": records,
    }
