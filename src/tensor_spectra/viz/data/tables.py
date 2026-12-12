"""Whitespace-separated data tables of depth profiles, layer spectra and occupied quantization
levels, readable by pgfplots."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import numpy as np

_STATISTICS = ("mean", "median", "min", "max", "q10", "q90", "count")


def column_name(metric: str) -> str:
    """pgfplots-safe column prefix of a metric path: ``sigma_ratios.10`` -> ``sigma_ratios_10``."""
    return re.sub(r"[^A-Za-z0-9]+", "_", metric).strip("_")


def _number(value: Any) -> str:
    if value is None:
        return "nan"
    value = float(value)
    if not np.isfinite(value):
        return "nan" if np.isnan(value) else ("inf" if value > 0 else "-inf")
    if value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.9g}"


def format_table(columns: dict[str, Sequence[Any]], comments: Sequence[str] = ()) -> str:
    """Render equal-length columns as a table with a header row (``nan`` for missing values).

    ``comments`` become leading ``%`` lines, which pgfplots skips.
    """
    lengths = {len(values) for values in columns.values()}
    if len(lengths) > 1:
        raise ValueError("table columns must have the same length")
    lines = [f"% {comment}" for comment in comments]
    lines.append(" ".join(columns))
    for row in zip(*columns.values(), strict=True):
        lines.append(" ".join(_number(value) for value in row))
    return "\n".join(lines) + "\n"


def metric_depth_table(
    rows_by_metric: dict[str, Sequence[dict[str, Any]]], comments: Sequence[str] = ()
) -> str:
    """One condition's depth profiles: a row per layer, the statistics of each metric.

    Columns are ``layer``, ``depth`` (relative, in [0, 1]), ``first_layer`` and
    ``last_layer`` (source decoder layers), then ``<metric>_<statistic>`` for every metric.
    """
    layers: dict[int, dict[str, Any]] = {}
    for rows in rows_by_metric.values():
        for row in rows:
            layers.setdefault(int(row["layer"]), row)
    order = sorted(layers)
    columns: dict[str, list[Any]] = {
        "layer": order,
        "depth": [layers[layer].get("relative_depth") for layer in order],
        "first_layer": [min(layers[layer]["source_layers"]) for layer in order],
        "last_layer": [max(layers[layer]["source_layers"]) for layer in order],
    }
    for metric, rows in rows_by_metric.items():
        by_layer = {int(row["layer"]): row for row in rows}
        prefix = column_name(metric)
        for statistic in _STATISTICS:
            columns[f"{prefix}_{statistic}"] = [
                by_layer[layer][statistic] if layer in by_layer else None for layer in order
            ]
    return format_table(columns, comments)


def rope_comparison_table(
    profiles: dict[str, Sequence[dict[str, Any]]], comments: Sequence[str] = ()
) -> str:
    """One condition's pre/post-RoPE profiles, laid out as :func:`metric_depth_table`.

    Metric prefixes are ``pre_<metric>``, ``post_<metric>`` (``pre_rank_stable``) and
    ``spectrum_relative_change``.
    """
    return metric_depth_table(profiles, comments)


def layer_spectra_table(rows: Sequence[dict[str, Any]], comments: Sequence[str] = ()) -> str:
    """One condition's layer spectra: a row per index ``i``, ``l<layer>_<statistic>`` columns."""
    size = max((len(row["index"]) for row in rows), default=0)
    columns: dict[str, list[Any]] = {"index": list(range(1, size + 1))}
    for row in rows:
        for statistic in ("mean", "median", "min", "max"):
            values = [float(value) for value in row[statistic]]
            columns[f"l{row['layer']}_{statistic}"] = values + [None] * (size - len(values))
    return format_table(columns, comments)


def occupied_levels_table(rows: Sequence[dict[str, Any]], comments: Sequence[str] = ()) -> str:
    """Occupied levels per direction: a row per direction, ``<side>_b<bits>_<quantity>_<stat>``
    columns (``quantity`` is ``levels`` or ``entropy``, ``stat`` is ``mean``, ``min``, ``max``)
    and ``<side>_b<bits>_count`` (matrices summarized)."""
    size = max((len(row["direction"]) for row in rows), default=0)
    columns: dict[str, list[Any]] = {"direction": list(range(1, size + 1))}
    for row in rows:
        prefix = f"{row['side']}_b{row['bits']}"
        for quantity in ("levels", "entropy"):
            for statistic in ("mean", "min", "max"):
                values = [float(value) for value in row[quantity][statistic]]
                columns[f"{prefix}_{quantity}_{statistic}"] = values + [None] * (size - len(values))
        columns[f"{prefix}_count"] = [row["count"]] * size
    return format_table(columns, comments)
