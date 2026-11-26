"""Layer x unit metric grids."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from tensor_spectra.viz.data.common import (
    condition_label,
    nested_value,
    rank_capacity,
    representative_occurrences,
)
from tensor_spectra.viz.data.results import TargetOccurrence, ViewFilters, iter_units


def heatmap_data(
    occurrences: Sequence[TargetOccurrence],
    metric_path: tuple[str, ...] = ("rank", "effective_entropy"),
    filters: ViewFilters | None = None,
    *,
    normalize_rank: bool = False,
) -> dict[str, Any] | None:
    selected = representative_occurrences(occurrences)
    values: dict[tuple[int, int], list[float]] = defaultdict(list)
    for occurrence in selected:
        for layer, unit in iter_units(occurrence, filters):
            unit_index = unit.get("unit")
            if unit_index is None:
                unit_index = 0
            current = nested_value(unit, metric_path)
            if current is not None:
                if normalize_rank:
                    capacity = rank_capacity(occurrence, unit)
                    if capacity is None:
                        continue
                    current /= capacity
                values[(layer, unit_index)].append(current)
    if not values:
        return None
    layers = sorted({coordinate[0] for coordinate in values})
    units = sorted({coordinate[1] for coordinate in values})
    matrix = np.full((len(layers), len(units)), np.nan)
    for row, layer in enumerate(layers):
        for column, unit in enumerate(units):
            if (layer, unit) in values:
                matrix[row, column] = np.mean(values[(layer, unit)])
    return {
        "layers": layers,
        "units": units,
        "matrix": matrix,
        "condition": condition_label(selected),
        "sequence_length": selected[0].sequence_length,
        "model": selected[0].run.model,
        "sample_count": len(selected),
    }
