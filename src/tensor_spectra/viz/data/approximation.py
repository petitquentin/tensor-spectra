"""Averaged approximation-error curves."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from tensor_spectra.viz.data.common import condition_label, representative_occurrences
from tensor_spectra.viz.data.results import TargetOccurrence


def _mean_numeric_curves(curves: Sequence[Any]) -> list[float | None] | None:
    available = [curve for curve in curves if isinstance(curve, list)]
    if not available or len({len(curve) for curve in available}) != 1:
        return None
    averaged: list[float | None] = []
    for index in range(len(available[0])):
        values = [
            float(curve[index])
            for curve in available
            if isinstance(curve[index], (int, float)) and np.isfinite(curve[index])
        ]
        averaged.append(float(np.mean(values)) if values else None)
    return averaged


def _average_curve_section(
    sections: Sequence[dict[str, Any]], curve_names: Sequence[str]
) -> dict[str, Any]:
    if not sections:
        return {}
    result = dict(sections[0])
    for name in curve_names:
        averaged = _mean_numeric_curves([section.get(name) for section in sections])
        if averaged is not None:
            result[name] = averaged
    return result


def approximation_data(occurrences: Sequence[TargetOccurrence]) -> dict[str, Any] | None:
    selected = representative_occurrences(occurrences)
    blocks = [
        block
        for occurrence in selected
        if isinstance((block := occurrence.result.get("approximation")), dict)
        and block.get("enabled")
    ]
    if not blocks:
        return None
    result = dict(blocks[0])
    result["low_rank"] = _average_curve_section(
        [block.get("low_rank", {}) for block in blocks],
        ("frobenius_error", "spectral_error", "energy_retained"),
    )
    whitened = [
        whitening
        for block in blocks
        if isinstance((whitening := block.get("low_rank", {}).get("whitening")), dict)
        and whitening.get("applied")
    ]
    if whitened:
        result["low_rank"]["whitening"] = _average_curve_section(
            whitened, ("frobenius_error", "spectral_error", "energy_retained")
        )
    result["quantization"] = _average_curve_section(
        [block.get("quantization", {}) for block in blocks],
        ("frobenius_error", "mse", "sqnr_db"),
    )
    result["combined"] = _average_curve_section(
        [block.get("combined", {}) for block in blocks], ("best_error",)
    )
    functional_sections = [
        block.get("attention_aware", {})
        for block in blocks
        if block.get("attention_aware", {}).get("enabled")
    ]
    if functional_sections:
        functional = dict(functional_sections[0])
        functional["low_rank"] = _average_curve_section(
            [section.get("low_rank", {}) for section in functional_sections],
            ("logit_error", "attention_output_error"),
        )
        functional["quantization"] = _average_curve_section(
            [section.get("quantization", {}) for section in functional_sections],
            ("logit_error", "attention_output_error"),
        )
        result["attention_aware"] = functional
    result["records"] = [record for block in blocks for record in block.get("records", [])]
    result["selection"] = condition_label(selected)
    result["replicate_count"] = len(blocks)
    return result
