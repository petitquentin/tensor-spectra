"""Scalar unit metrics over depth: metric paths, layer positions, and per-layer summaries."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tensor_spectra.viz.data.common import array_value
from tensor_spectra.viz.data.results import TargetOccurrence, ViewFilters, iter_units

DEPTH_AXES = ("layer", "relative")
BANDS = ("minmax", "quantile")


def _resolve(value: Any, parts: Sequence[str]) -> Any:
    """Walk ``parts`` into nested dicts; keys may themselves contain dots (``"0.95"``)."""
    if not parts:
        return value
    if not isinstance(value, dict):
        return None
    for end in range(len(parts), 0, -1):
        key = ".".join(parts[:end])
        if key in value:
            found = _resolve(value[key], parts[end:])
            if found is not None:
                return found
    return None


def metric_value(unit: dict[str, Any], metric: str, result_path: Path) -> float | None:
    """The finite scalar at dotted path ``metric`` of one unit result, or ``None``.

    ``singular_values.<k>`` is ``sigma_k`` (1-based) of the unit's spectrum and
    ``centered_spectrum.singular_values.<k>`` that of its column-centered spectrum; every other path
    names a stored scalar, e.g. ``sigma_ratios.10``, ``offset.cos_u1_ones``,
    ``offset.bias.to_sigma1``, ``centered_spectrum.energy_rank.0.95`` or ``rank.effective_entropy``.
    """
    parts = metric.split(".")
    if len(parts) >= 2 and parts[-2] == "singular_values" and parts[-1].isdigit():
        container = _resolve(unit, parts[:-2])
        if not isinstance(container, dict):
            return None
        values = array_value(container, "singular_values", result_path)
        index = int(parts[-1])
        if values is None or not 1 <= index <= len(values):
            return None
        value = float(values[index - 1])
    else:
        found = _resolve(unit, parts)
        if not isinstance(found, (int, float)) or isinstance(found, bool):
            return None
        value = float(found)
    return value if np.isfinite(value) else None


def layer_positions(occurrence: TargetOccurrence) -> dict[int, dict[str, Any]]:
    """Source decoder layers and relative depth in [0, 1] of each result layer.

    A composed record (``analysis.compose: layer_group``) sits at the mean of its source
    layers; depth is relative to the span of all source layers, dropped trailing ones
    included, so models with different layer counts share one axis.
    """
    indices = [layer["layer"] for layer in occurrence.result.get("layers", [])]
    composition = occurrence.result.get("composition") or {}
    groups = composition.get("groups")
    if composition.get("mode") in {"layer", "layer_group"} and isinstance(groups, list) and groups:
        sources = {index: list(group) for index, group in enumerate(groups)}
        everything = [layer for group in groups for layer in group]
        everything += list(composition.get("dropped_layers") or [])
    else:
        sources = {index: [index] for index in indices}
        everything = indices
    if not everything:
        return {}
    low, high = min(everything), max(everything)
    span = high - low
    positions = {}
    for index in indices:
        source = sources.get(index, [index])
        centre = float(np.mean(source))
        positions[index] = {
            "source_layers": source,
            "relative_depth": (centre - low) / span if span > 0 else 0.0,
        }
    return positions


def composition_mode(occurrences: Sequence[TargetOccurrence]) -> str:
    """``layer_group`` when any occurrence holds layer groups, else ``layer``."""
    for occurrence in occurrences:
        if (occurrence.result.get("composition") or {}).get("mode") == "layer_group":
            return "layer_group"
    return "layer"


def depth_axis_label(occurrences: Sequence[TargetOccurrence], depth: str = "layer") -> str:
    """Axis label for a depth axis: relative depth, layer group, or layer."""
    if depth == "relative":
        return "Relative depth"
    return "Layer group" if composition_mode(occurrences) == "layer_group" else "Layer"


def summarize(values: Sequence[float]) -> dict[str, Any]:
    """Mean, median, extremes, 10/90% quantiles and count of a non-empty sample."""
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
        "q10": float(np.quantile(array, 0.10)),
        "q90": float(np.quantile(array, 0.90)),
        "count": len(array),
        "values": [float(value) for value in array],
    }


def _keep(occurrence: TargetOccurrence, filters: ViewFilters) -> bool:
    if filters.models is not None and occurrence.run.model not in filters.models:
        return False
    return not (
        occurrence.sequence_length is not None
        and filters.sequence_lengths is not None
        and occurrence.sequence_length not in filters.sequence_lengths
    )


def metric_depth_profiles(
    occurrences: Sequence[TargetOccurrence], metric: str, filters: ViewFilters | None = None
) -> list[dict[str, Any]]:
    """Per model, length and layer: the distribution of ``metric`` over units and samples.

    Each row holds the summary of :func:`summarize`, the layer's ``source_layers`` and
    ``relative_depth``. Without per-unit results (``per_layer`` granularity) the layer
    summary's mean of ``metric`` stands for the layer. Invalid units and non-finite values
    are left out.
    """
    active = filters or ViewFilters()
    collected: dict[tuple[str, int | None, int], list[float]] = {}
    positions: dict[tuple[str, int | None, int], dict[str, Any]] = {}
    for occurrence in occurrences:
        if not _keep(occurrence, active):
            continue
        layer_position = layer_positions(occurrence)
        found = False
        for layer, unit in iter_units(occurrence, active):
            found = True
            if unit.get("valid") is False:
                continue
            value = metric_value(unit, metric, occurrence.run.path)
            if value is None:
                continue
            key = (occurrence.run.model, occurrence.sequence_length, layer)
            collected.setdefault(key, []).append(value)
            positions[key] = layer_position.get(layer, {})
        if found:
            continue
        for layer in occurrence.result.get("layers", []):
            index = layer["layer"]
            if active.layers is not None and index not in active.layers:
                continue
            summary = layer.get("layer_summary", {}).get(metric)
            value = summary.get("mean") if isinstance(summary, dict) else None
            if not isinstance(value, (int, float)) or not np.isfinite(value):
                continue
            key = (occurrence.run.model, occurrence.sequence_length, index)
            collected.setdefault(key, []).append(float(value))
            positions[key] = layer_position.get(index, {})
    rows = []
    for key in sorted(collected, key=lambda item: (item[0], item[1] or -1, item[2])):
        model, length, layer = key
        rows.append(
            {
                "model": model,
                "sequence_length": length,
                "layer": layer,
                "source_layers": positions[key].get("source_layers", [layer]),
                "relative_depth": positions[key].get("relative_depth"),
                **summarize(collected[key]),
            }
        )
    return rows


def layer_spectra_profiles(
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters | None = None,
    *,
    centered: bool = False,
) -> list[dict[str, Any]]:
    """Per model, length and layer: ``sigma_i`` summarized over units and samples.

    ``centered`` reads the column-centered spectra (``analysis.offset.centered_spectrum``).
    Spectra of one layer are cut to the shortest of them, so every index has the same
    population. Rows hold ``index`` (1-based) and ``mean``/``median``/``min``/``max`` arrays.
    """
    active = filters or ViewFilters()
    collected: dict[tuple[str, int | None, int], list[np.ndarray]] = {}
    positions: dict[tuple[str, int | None, int], dict[str, Any]] = {}
    for occurrence in occurrences:
        if not _keep(occurrence, active):
            continue
        layer_position = layer_positions(occurrence)
        for layer, unit in iter_units(occurrence, active):
            if unit.get("valid") is False:
                continue
            container = unit.get("centered_spectrum") if centered else unit
            if not isinstance(container, dict) or container.get("valid") is False:
                continue
            values = array_value(container, "singular_values", occurrence.run.path)
            if values is None or values.ndim != 1 or not values.size:
                continue
            if not np.all(np.isfinite(values)):
                continue
            key = (occurrence.run.model, occurrence.sequence_length, layer)
            collected.setdefault(key, []).append(values)
            positions[key] = layer_position.get(layer, {})
    rows = []
    for key in sorted(collected, key=lambda item: (item[0], item[1] or -1, item[2])):
        model, length, layer = key
        size = min(len(values) for values in collected[key])
        stacked = np.stack([values[:size] for values in collected[key]])
        rows.append(
            {
                "model": model,
                "sequence_length": length,
                "layer": layer,
                "source_layers": positions[key].get("source_layers", [layer]),
                "relative_depth": positions[key].get("relative_depth"),
                "index": np.arange(1, size + 1),
                "mean": stacked.mean(axis=0),
                "median": np.median(stacked, axis=0),
                "min": stacked.min(axis=0),
                "max": stacked.max(axis=0),
                "count": len(stacked),
            }
        )
    return rows
