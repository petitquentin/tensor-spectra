"""Scalar metrics against (relative) depth across models, and per-layer singular spectra."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from matplotlib.figure import Figure

from tensor_spectra.viz.data import (
    TargetOccurrence,
    ViewFilters,
    depth_axis_label,
    layer_spectra_profiles,
    metric_depth_profiles,
    representative_occurrences,
)
from tensor_spectra.viz.figures.common import condition_series_label, profile_groups
from tensor_spectra.viz.style import plt

DEFAULT_DEPTH_METRICS = ("singular_values.1",)

_BAND_LABELS = {"minmax": "min-max", "quantile": "10-90%"}
_BAND_KEYS = {"minmax": ("min", "max"), "quantile": ("q10", "q90")}


def metric_label(metric: str) -> str:
    """Readable axis label of a metric path (``singular_values.10`` -> ``$\\sigma_{10}$``)."""
    parts = metric.split(".")
    if len(parts) >= 2 and parts[-2] == "singular_values" and parts[-1].isdigit():
        prefix = "centered " if parts[0] == "centered_spectrum" else ""
        return rf"{prefix}$\sigma_{{{parts[-1]}}}$"
    if len(parts) >= 2 and parts[-2] == "sigma_ratios" and parts[-1].isdigit():
        prefix = "centered " if parts[0] == "centered_spectrum" else ""
        return rf"{prefix}$\sigma_1/\sigma_{{{parts[-1]}}}$"
    return metric


def _use_log_scale(values: Sequence[float]) -> bool:
    array = np.asarray(values, dtype=float)
    return bool(array.size) and bool(np.all(array > 0)) and array.max() / array.min() > 50


def _group_ticks(axis: Any, rows: Sequence[dict[str, Any]]) -> None:
    """Label layer-group ticks with their source decoder layers (``0-3``)."""
    layers = sorted({int(row["layer"]): row for row in rows}.items())
    if not layers or len(layers) > 24:
        return
    axis.set_xticks([layer for layer, _ in layers])
    labels = []
    for layer, row in layers:
        source = row["source_layers"]
        labels.append(f"{min(source)}-{max(source)}" if len(source) > 1 else str(layer))
    axis.set_xticklabels(labels, rotation=45 if len(layers) > 10 else 0, fontsize=7)


def metric_depth_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters,
    size: tuple[float, float],
    *,
    metrics: Sequence[str] = DEFAULT_DEPTH_METRICS,
    depth: str = "layer",
    band: str = "minmax",
) -> Figure | None:
    """One panel per metric; one mean line per model/length with a min-max or 10-90% band."""
    profiles = {metric: metric_depth_profiles(occurrences, metric, filters) for metric in metrics}
    profiles = {metric: rows for metric, rows in profiles.items() if rows}
    if not profiles:
        return None
    low_key, high_key = _BAND_KEYS[band]
    figure, axes = plt.subplots(
        len(profiles),
        1,
        squeeze=False,
        figsize=(max(size[0], 7), max(size[1], 3.5) * len(profiles)),
    )
    x_key = "relative_depth" if depth == "relative" else "layer"
    for axis, (metric, rows) in zip(axes.flat, profiles.items(), strict=True):
        groups = profile_groups(rows)
        for (model, length), values in groups:
            values = sorted(values, key=lambda row: row[x_key])
            x = np.asarray([row[x_key] for row in values], dtype=float)
            mean = np.asarray([row["mean"] for row in values], dtype=float)
            (line,) = axis.plot(
                x, mean, marker="o", markersize=3, label=condition_series_label(model, length)
            )
            if any(row["count"] > 1 for row in values):
                axis.fill_between(
                    x,
                    [row[low_key] for row in values],
                    [row[high_key] for row in values],
                    color=line.get_color(),
                    alpha=0.16,
                    linewidth=0,
                )
        if _use_log_scale([value for row in rows for value in row["values"]]):
            axis.set_yscale("log")
        if depth == "relative":
            axis.set_xlim(-0.02, 1.02)
        elif len(groups) == 1:
            _group_ticks(axis, rows)
        axis.set_xlabel(depth_axis_label(occurrences, depth))
        axis.set_ylabel(metric_label(metric))
        axis.grid(True, which="minor", alpha=0.12, linestyle=":")
        axis.legend(fontsize=7, title=f"mean; band = {_BAND_LABELS[band]}", title_fontsize=7)
    figure.suptitle(target)
    return figure


def layer_spectra_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters,
    size: tuple[float, float],
) -> Figure | None:
    """Mean ``sigma_i`` of every layer for one condition, raw and (if stored) centered.

    Several conditions are never pooled: the longest model/length condition is drawn.
    """
    occurrences = representative_occurrences(occurrences)
    panels = [
        (title, rows)
        for title, rows in (
            ("Singular values", layer_spectra_profiles(occurrences, filters)),
            (
                "Column-centered singular values",
                layer_spectra_profiles(occurrences, filters, centered=True),
            ),
        )
        if rows
    ]
    if not panels:
        return None
    figure, axes = plt.subplots(
        1, len(panels), squeeze=False, figsize=(max(size[0], 5 * len(panels)), max(size[1], 4))
    )
    colormap = plt.get_cmap("viridis")
    for axis, (title, rows) in zip(axes.flat, panels, strict=True):
        for row in rows:
            position = row["relative_depth"] if row["relative_depth"] is not None else 0.0
            source = row["source_layers"]
            label = f"{min(source)}-{max(source)}" if len(source) > 1 else str(row["layer"])
            axis.plot(row["index"], row["mean"], color=colormap(position), label=label)
        axis.set_xscale("log")
        if all(np.all(np.asarray(row["mean"]) > 0) for row in rows):
            axis.set_yscale("log")
        axis.set_xlabel("Index $i$")
        axis.set_ylabel(r"Mean $\sigma_i$")
        axis.set_title(title)
        if len(rows) <= 12:
            axis.legend(fontsize=6, title=depth_axis_label(occurrences), title_fontsize=6)
    first = panels[0][1][0]
    condition = condition_series_label(first["model"], first["sequence_length"])
    count = max(row["count"] for row in panels[0][1])
    figure.suptitle(f"{target} · {condition} (n={count} per layer)")
    return figure
