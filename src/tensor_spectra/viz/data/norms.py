"""Norm series and depth profiles."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from tensor_spectra.viz.data.common import (
    condition_label,
    distribution_summary,
    representative_occurrences,
)
from tensor_spectra.viz.data.results import TargetOccurrence, ViewFilters, iter_units


def norm_series(
    occurrences: Sequence[TargetOccurrence], filters: ViewFilters | None = None
) -> dict[str, list[tuple[str, float]]]:
    result: dict[str, list[tuple[str, float]]] = {"row": [], "column": []}
    for occurrence in occurrences:
        for layer, unit in iter_units(occurrence, filters):
            label = f"L{layer}/U{unit.get('unit')}"
            for name, key in (("row", "row_norm_stats"), ("column", "col_norm_stats")):
                stats = unit.get(key)
                if isinstance(stats, dict) and isinstance(stats.get("mean"), (int, float)):
                    result[name].append((label, float(stats["mean"])))
    return {name: values for name, values in result.items() if values}


def norm_depth_profiles(
    occurrences: Sequence[TargetOccurrence], filters: ViewFilters | None = None
) -> dict[str, Any] | None:
    """Summarize row/column norm tails and outlier fractions for one condition."""
    selected = representative_occurrences(occurrences)
    active = filters or ViewFilters()
    collected: dict[tuple[str, int], list[float]] = defaultdict(list)
    for occurrence in selected:
        for layer, unit in iter_units(occurrence, active):
            for prefix, key in (("row", "row_norm_stats"), ("column", "col_norm_stats")):
                stats = unit.get(key)
                if not isinstance(stats, dict):
                    continue
                median = stats.get("p50")
                for statistic in ("p50", "p99", "max"):
                    value = stats.get(statistic)
                    if isinstance(value, (int, float)) and np.isfinite(value):
                        collected[(f"{prefix}_{statistic}", layer)].append(float(value))
                if (
                    isinstance(median, (int, float))
                    and median > 0
                    and isinstance(stats.get("p99"), (int, float))
                ):
                    collected[(f"{prefix}_tail_ratio", layer)].append(
                        float(stats["p99"]) / float(median)
                    )
            column_stats = unit.get("col_norm_stats", {})
            shape = unit.get("shape")
            column_count = shape[1] if isinstance(shape, list) and len(shape) == 2 else None
            outliers = column_stats.get("outlier_count") if isinstance(column_stats, dict) else None
            if (
                isinstance(outliers, (int, float))
                and isinstance(column_count, int)
                and column_count > 0
            ):
                collected[("column_outlier_fraction", layer)].append(float(outliers) / column_count)

    if not collected:
        return None
    profiles: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (name, layer), values in sorted(collected.items()):
        profiles[name].append({"layer": layer, **distribution_summary(values)})
    return {"condition": condition_label(selected), "profiles": dict(profiles)}
