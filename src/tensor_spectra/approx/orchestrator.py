"""Apply reconstruction approximation curves to normalized target bundles."""

from __future__ import annotations

from typing import Any

import numpy as np

from tensor_spectra.approx.combined import combined_pareto
from tensor_spectra.approx.low_rank import low_rank_curve, svd64
from tensor_spectra.approx.quant import quantization_curve
from tensor_spectra.config import TensorSpectraConfig
from tensor_spectra.extraction import TargetBundle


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


def analyze_bundle_approximation(
    bundle: TargetBundle, config: TensorSpectraConfig
) -> dict[str, Any]:
    """Compute per-record curves and target means without target-specific assumptions."""
    if not config.approximation.enabled:
        return {"enabled": False, "reason": "approximation.enabled is false"}
    if (
        config.approximation.targets is not None
        and bundle.target not in config.approximation.targets
    ):
        return {"enabled": False, "reason": "target is excluded by approximation.targets"}
    low_rank_config = config.approximation.low_rank
    quantization_config = config.approximation.quantization
    combined_config = config.approximation.combined
    records: list[dict[str, Any]] = []
    for record in bundle.records:
        decomposition = (
            svd64(record.matrix) if not low_rank_config.whiten or combined_config.enabled else None
        )
        low_rank = low_rank_curve(
            record.matrix,
            low_rank_config.ranks,
            error_norms=low_rank_config.error_norms,
            whiten=low_rank_config.whiten,
            per_row_error=low_rank_config.per_row_error,
            decomposition=decomposition,
        )
        quantization = quantization_curve(
            record.matrix,
            quantization_config.bits,
            scheme=quantization_config.scheme,
            granularity=quantization_config.granularity,
            group_size=quantization_config.group_size,
            clip_percentile=quantization_config.clip_percentile,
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
        "whitened": low_rank_config.whiten,
        "k_0.95_mean": float(np.mean([item["low_rank"]["k_0.95"] for item in records])),
    }
    for key in ("frobenius_error", "spectral_error", "energy_retained"):
        curve = _mean_curve(records, "low_rank", key)
        if curve:
            low_rank_aggregate[key] = curve
    quantization_aggregate = {
        "bits": first["quantization"]["bits"],
        "scheme": quantization_config.scheme,
        "granularity": quantization_config.granularity,
        "frobenius_error": _mean_curve(records, "quantization", "frobenius_error"),
        "mse": _mean_curve(records, "quantization", "mse"),
        "sqnr_db": _mean_curve(records, "quantization", "sqnr_db"),
    }
    if combined_config.enabled:
        combined_aggregate: dict[str, Any] = {
            "budgets_bits_per_value": first["combined"]["budgets_bits_per_value"],
            "best_error": _mean_curve(records, "combined", "best_error"),
            "chosen_rank": first["combined"]["chosen_rank"],
            "chosen_bits": first["combined"]["chosen_bits"],
        }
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
