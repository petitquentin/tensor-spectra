"""Pre- vs post-RoPE depth profiles of the ``rope_comparison`` block (keys and queries)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from tensor_spectra.viz.data.depth import layer_positions, summarize
from tensor_spectra.viz.data.results import TargetOccurrence, ViewFilters

ROPE_TARGETS = ("kv_cache.K", "queries.Q")
# Scalars of each side, in panel order; energy ranks and sigma ratios follow, then the change.
# The Frobenius norm is left out: RoPE rotates each token row, so it is the same on both sides.
_SCALARS = ("norms.spectral", "rank.stable", "rank.effective_entropy", "condition_number")
SPECTRUM_CHANGE = "spectrum_relative_change"


def _keep(occurrence: TargetOccurrence, filters: ViewFilters) -> bool:
    if filters.models is not None and occurrence.run.model not in filters.models:
        return False
    return not (
        occurrence.sequence_length is not None
        and filters.sequence_lengths is not None
        and occurrence.sequence_length not in filters.sequence_lengths
    )


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _side_values(side: dict[str, Any]) -> dict[str, float]:
    """Finite scalars of one side, keyed by metric path (``energy_rank.0.9``)."""
    values: dict[str, float] = {}
    for path in _SCALARS:
        group, _, key = path.rpartition(".")
        container = side.get(group) if group else side
        if isinstance(container, dict) and (number := _number(container.get(key))) is not None:
            values[path] = number
    for group in ("energy_rank", "sigma_ratios"):
        entries = side.get(group)
        if isinstance(entries, dict):
            for sub, value in entries.items():
                if (number := _number(value)) is not None:
                    values[f"{group}.{sub}"] = number
    return values


def _metric_order(path: str) -> tuple[int, float, int]:
    """Panel order: scalars, energy ranks, sigma ratios, spectrum change; pre before post."""
    side, _, metric = path.partition(".") if path.startswith(("pre.", "post.")) else ("", "", path)
    side_rank = 0 if side == "pre" else 1
    if metric in _SCALARS:
        return (_SCALARS.index(metric), 0.0, side_rank)
    if metric == SPECTRUM_CHANGE:
        return (len(_SCALARS) + 2, 0.0, side_rank)
    group, _, sub = metric.partition(".")
    try:
        position = float(sub)
    except ValueError:
        position = math.inf
    return (len(_SCALARS) + (group == "sigma_ratios"), position, side_rank)


def rope_comparison_profiles(
    occurrences: Sequence[TargetOccurrence], filters: ViewFilters | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Per model, length and layer: each ``rope_comparison`` metric over units and samples.

    Keys are ``pre.<metric>`` and ``post.<metric>`` (``norms.spectral``, ``rank.stable``,
    ``rank.effective_entropy``, ``condition_number``, ``energy_rank.<t>``, ``sigma_ratios.<k>``,
    the paths of the spectral metrics) and
    ``spectrum_relative_change``, in panel order; rows have the layout of
    :func:`~tensor_spectra.viz.data.metric_depth_profiles`. Invalid sides and non-finite
    values are left out; occurrences without an enabled comparison contribute nothing.
    """
    active = filters or ViewFilters()
    collected: dict[str, dict[tuple[str, int | None, int], list[float]]] = {}
    positions: dict[tuple[str, int | None, int], dict[str, Any]] = {}
    for occurrence in occurrences:
        comparison = occurrence.result.get("rope_comparison")
        if not isinstance(comparison, dict) or not comparison.get("enabled"):
            continue
        if not _keep(occurrence, active):
            continue
        layer_position = layer_positions(occurrence)
        for record in comparison.get("records", []):
            layer, unit = record.get("layer"), record.get("unit")
            if active.layers is not None and layer not in active.layers:
                continue
            if active.units is not None and unit not in active.units:
                continue
            key = (occurrence.run.model, occurrence.sequence_length, int(layer))
            positions[key] = layer_position.get(int(layer), {})
            values: dict[str, float] = {}
            for side in ("pre", "post"):
                block = record.get(side)
                if isinstance(block, dict) and block.get("valid", True):
                    values.update(
                        (f"{side}.{path}", value) for path, value in _side_values(block).items()
                    )
            if (change := _number(record.get(SPECTRUM_CHANGE))) is not None:
                values[SPECTRUM_CHANGE] = change
            for path, value in values.items():
                collected.setdefault(path, {}).setdefault(key, []).append(value)
    profiles: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(collected, key=_metric_order):
        by_layer = collected[path]
        profiles[path] = [
            {
                "model": model,
                "sequence_length": length,
                "layer": layer,
                "source_layers": positions[key].get("source_layers", [layer]),
                "relative_depth": positions[key].get("relative_depth"),
                **summarize(by_layer[key]),
            }
            for key in sorted(by_layer, key=lambda item: (item[0], item[1] or -1, item[2]))
            for model, length, layer in [key]
        ]
    return profiles
