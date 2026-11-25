"""Rank descriptors versus depth and sequence length."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from tensor_spectra.viz.data.common import distribution_summary, nested_value, rank_capacity
from tensor_spectra.viz.data.results import TargetOccurrence, ViewFilters, iter_units

RANK_METRIC_PATHS: dict[str, tuple[str, ...]] = {
    "effective_rank": ("rank", "effective_entropy"),
    "stable_rank": ("rank", "stable"),
    "energy_rank_0.95": ("energy_rank", "0.95"),
    "condition_number": ("condition_number",),
    "decay_alpha": ("decay", "alpha"),
    "decay_r2": ("decay", "r2"),
}


def _summary_mean(layer: dict[str, Any], path: str) -> float | None:
    value = layer.get("layer_summary", {}).get(path)
    return value.get("mean") if isinstance(value, dict) else None


def rank_depth_series(
    occurrences: Sequence[TargetOccurrence], filters: ViewFilters | None = None
) -> dict[str, list[tuple[int, float]]]:
    active = filters or ViewFilters()
    accumulated: dict[str, dict[int, list[float]]] = {
        "effective_rank": defaultdict(list),
        "stable_rank": defaultdict(list),
        "energy_rank_0.95": defaultdict(list),
        "condition_number": defaultdict(list),
    }
    paths = {
        "effective_rank": "rank.effective_entropy",
        "stable_rank": "rank.stable",
        "energy_rank_0.95": "energy_rank.0.95",
        "condition_number": "condition_number",
    }
    for occurrence in occurrences:
        for layer in occurrence.result.get("layers", []):
            index = layer["layer"]
            if active.layers is not None and index not in active.layers:
                continue
            for name, path in paths.items():
                value = _summary_mean(layer, path)
                if isinstance(value, (int, float)) and np.isfinite(value):
                    accumulated[name][index].append(float(value))
    return {
        name: [(layer, float(np.mean(values))) for layer, values in sorted(by_layer.items())]
        for name, by_layer in accumulated.items()
        if by_layer
    }


def rank_depth_profiles(
    occurrences: Sequence[TargetOccurrence], filters: ViewFilters | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Return per-condition depth profiles with head/sample dispersion.

    Rank-like metrics are normalized by the maximum possible matrix rank. Stable rank and
    condition number retain their natural scales.
    """
    active = filters or ViewFilters()
    collected: dict[tuple[str, str, int | None, int], list[float]] = defaultdict(list)
    normalized_names = {"effective_rank", "energy_rank_0.95"}
    for occurrence in occurrences:
        occurrence_has_units = False
        for layer, unit in iter_units(occurrence, active):
            occurrence_has_units = True
            capacity = rank_capacity(occurrence, unit)
            for name, path in RANK_METRIC_PATHS.items():
                if name in {"decay_alpha", "decay_r2"}:
                    continue
                value = nested_value(unit, path)
                if value is None:
                    continue
                if name in normalized_names:
                    if capacity is None:
                        continue
                    value /= capacity
                key = (name, occurrence.run.model, occurrence.sequence_length, layer)
                collected[key].append(value)
        # Coarser output granularities retain layer means but not per-unit values.
        if not occurrence_has_units:
            capacity = rank_capacity(occurrence)
            layers = occurrence.result.get("layers", [])
            for layer in layers:
                index = layer["layer"]
                if active.layers is not None and index not in active.layers:
                    continue
                for name, summary_path in {
                    "effective_rank": "rank.effective_entropy",
                    "stable_rank": "rank.stable",
                    "energy_rank_0.95": "energy_rank.0.95",
                    "condition_number": "condition_number",
                }.items():
                    value = _summary_mean(layer, summary_path)
                    if value is None:
                        continue
                    if name in normalized_names:
                        if capacity is None:
                            continue
                        value /= capacity
                    key = (name, occurrence.run.model, occurrence.sequence_length, index)
                    collected[key].append(value)
            if not layers:
                trends = occurrence.result.get("cross_layer_trends", {})
                trend_groups = {
                    "effective_rank": trends.get("effective_entropy", []),
                    "stable_rank": trends.get("stable_rank", []),
                    "energy_rank_0.95": trends.get("energy_rank", {}).get("0.95", []),
                }
                for name, rows in trend_groups.items():
                    for row in rows:
                        value = row.get("mean") if isinstance(row, dict) else None
                        index = row.get("layer") if isinstance(row, dict) else None
                        if not isinstance(index, int) or not isinstance(value, (int, float)):
                            continue
                        value = float(value)
                        if name in normalized_names:
                            if capacity is None:
                                continue
                            value /= capacity
                        key = (name, occurrence.run.model, occurrence.sequence_length, index)
                        collected[key].append(value)

    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ordering = lambda item: (  # noqa: E731 - compact deterministic composite key
        item[0][0],
        item[0][1],
        -1 if item[0][2] is None else item[0][2],
        item[0][3],
    )
    for (name, model, length, layer), values in sorted(collected.items(), key=ordering):
        result[name].append(
            {
                "model": model,
                "sequence_length": length,
                "layer": layer,
                **distribution_summary(values),
            }
        )
    return dict(result)


def rank_length_series(
    occurrences: Sequence[TargetOccurrence], metric: str = "rank.effective_entropy"
) -> list[tuple[int, float]]:
    by_length: dict[int, list[float]] = defaultdict(list)
    for occurrence in occurrences:
        if occurrence.static or occurrence.sequence_length is None:
            continue
        summary = occurrence.result.get("model_summary", {}).get(metric)
        if isinstance(summary, dict) and isinstance(summary.get("mean"), (int, float)):
            by_length[occurrence.sequence_length].append(float(summary["mean"]))
    return [(length, float(np.mean(values))) for length, values in sorted(by_length.items())]


def rank_length_profiles(
    occurrences: Sequence[TargetOccurrence], filters: ViewFilters | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Return normalized rank and stable-rank distributions over sequence length."""
    active = filters or ViewFilters()
    collected: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    paths = {
        "effective_rank_fraction": RANK_METRIC_PATHS["effective_rank"],
        "energy_rank_0.95_fraction": RANK_METRIC_PATHS["energy_rank_0.95"],
        "stable_rank": RANK_METRIC_PATHS["stable_rank"],
    }
    for occurrence in occurrences:
        if occurrence.static or occurrence.sequence_length is None:
            continue
        occurrence_has_values = False
        for _, unit in iter_units(occurrence, active):
            capacity = rank_capacity(occurrence, unit)
            for name, path in paths.items():
                value = nested_value(unit, path)
                if value is None:
                    continue
                if name.endswith("_fraction"):
                    if capacity is None:
                        continue
                    value /= capacity
                collected[(name, occurrence.run.model, occurrence.sequence_length)].append(value)
                occurrence_has_values = True
        if occurrence_has_values:
            continue
        capacity = rank_capacity(occurrence)
        summary_paths = {
            "effective_rank_fraction": "rank.effective_entropy",
            "energy_rank_0.95_fraction": "energy_rank.0.95",
            "stable_rank": "rank.stable",
        }
        for name, summary_path in summary_paths.items():
            summary = occurrence.result.get("model_summary", {}).get(summary_path)
            value = summary.get("mean") if isinstance(summary, dict) else None
            if not isinstance(value, (int, float)) or not np.isfinite(value):
                continue
            value = float(value)
            if name.endswith("_fraction"):
                if capacity is None:
                    continue
                value /= capacity
            collected[(name, occurrence.run.model, occurrence.sequence_length)].append(value)

    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (name, model, length), values in sorted(collected.items()):
        result[name].append(
            {
                "model": model,
                "sequence_length": length,
                **distribution_summary(values),
            }
        )
    return dict(result)
