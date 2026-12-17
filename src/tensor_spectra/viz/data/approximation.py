"""Averaged approximation-error curves and per-direction occupied quantization levels."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from tensor_spectra.viz.data.common import condition_label, representative_occurrences
from tensor_spectra.viz.data.results import TargetOccurrence, ViewFilters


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


# Attention-aware curves; the keys-only / values-only ones exist with attention_aware.separate_kv.
FUNCTIONAL_CURVES = (
    "logit_error",
    "attention_output_error",
    "attention_output_error_keys_only",
    "attention_output_error_values_only",
)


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
        and whitening.get("enabled")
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
            FUNCTIONAL_CURVES,
        )
        functional["quantization"] = _average_curve_section(
            [section.get("quantization", {}) for section in functional_sections],
            FUNCTIONAL_CURVES,
        )
        result["attention_aware"] = functional
    result["records"] = [record for block in blocks for record in block.get("records", [])]
    result["selection"] = condition_label(selected)
    result["replicate_count"] = len(blocks)
    return result


FACTOR_SIDES = ("left", "right")


def _side_bits(point: dict[str, Any], side: str) -> int | None:
    bits = point.get(f"{side}_bits", point.get("bits"))
    return bits if isinstance(bits, int) and not isinstance(bits, bool) else None


def occupied_levels_profiles(
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters | None = None,
    *,
    rank: int | None = None,
) -> list[dict[str, Any]]:
    """Occupied quantization levels per factor direction, summarized over matrices.

    Reads ``approximation.records[].combined.surface[].occupied_levels``
    (``approximation.combined.occupied_levels: true``) at ``rank`` (default: the largest
    rank with occupied levels, so every direction is shown). One row per factor side
    (``left``: columns of ``A``; ``right``: rows of ``B``) and bit width of that factor, with
    ``direction`` (1-based) and ``levels`` / ``entropy`` arrays of ``mean``, ``min`` and
    ``max`` over the matrices (layers, units and samples) kept by ``filters``. Each matrix
    counts once per side and width, even when it was paired with several widths of the other
    factor (its own codes do not depend on them).
    """
    active = filters or ViewFilters()
    points: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for occurrence in occurrences:
        block = occurrence.result.get("approximation")
        if not isinstance(block, dict) or not block.get("enabled"):
            continue
        for record in block.get("records", []):
            if active.layers is not None and record.get("layer") not in active.layers:
                continue
            if active.units is not None and record.get("unit") not in active.units:
                continue
            for point in (record.get("combined") or {}).get("surface", []):
                if isinstance(point.get("occupied_levels"), dict):
                    points.append((record, point))
    if not points:
        return []
    chosen = rank if rank is not None else max(int(point["rank"]) for _, point in points)
    collected: dict[tuple[str, int], dict[int, tuple[list[int], list[float]]]] = {}
    for record, point in points:
        if point.get("rank") != chosen:
            continue
        occupied = point["occupied_levels"]
        for side in FACTOR_SIDES:
            bits = _side_bits(point, side)
            levels = occupied.get(side)
            entropy = occupied.get(f"{side}_entropy_bits")
            if bits is None or not isinstance(levels, list) or not isinstance(entropy, list):
                continue
            collected.setdefault((side, bits), {}).setdefault(id(record), (levels, entropy))
    rows = []
    for (side, bits), by_record in sorted(
        collected.items(), key=lambda item: (FACTOR_SIDES.index(item[0][0]), item[0][1])
    ):
        size = min(len(levels) for levels, _ in by_record.values())
        if not size:
            continue
        levels = np.asarray([item[:size] for item, _ in by_record.values()], dtype=np.float64)
        entropy = np.asarray([item[:size] for _, item in by_record.values()], dtype=np.float64)
        rows.append(
            {
                "side": side,
                "bits": bits,
                "rank": chosen,
                "direction": np.arange(1, size + 1),
                "levels": {
                    "mean": levels.mean(axis=0),
                    "min": levels.min(axis=0),
                    "max": levels.max(axis=0),
                },
                "entropy": {
                    "mean": entropy.mean(axis=0),
                    "min": entropy.min(axis=0),
                    "max": entropy.max(axis=0),
                },
                "count": len(levels),
            }
        )
    return rows
