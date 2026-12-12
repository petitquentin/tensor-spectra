"""Pre- vs post-RoPE spectral metrics of keys and queries against depth (``rope_comparison``)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from matplotlib.figure import Figure

from tensor_spectra.viz.data import (
    TargetOccurrence,
    ViewFilters,
    depth_axis_label,
    representative_occurrences,
)
from tensor_spectra.viz.data.rope import SPECTRUM_CHANGE, rope_comparison_profiles
from tensor_spectra.viz.figures.common import condition_series_label
from tensor_spectra.viz.figures.depth import _group_ticks, _use_log_scale, metric_label
from tensor_spectra.viz.style import plt

_SIDES = (("pre", "pre-RoPE", "--"), ("post", "post-RoPE", "-"))
_LABELS = {
    "norms.spectral": r"$\sigma_1$",
    "rank.stable": "stable rank",
    "rank.effective_entropy": "effective rank",
    "condition_number": r"$\kappa = \sigma_1/\sigma_{\min}$",
    SPECTRUM_CHANGE: r"$\|s_{post} - s_{pre}\| / \|s_{pre}\|$",
}


def _label(metric: str) -> str:
    if metric in _LABELS:
        return _LABELS[metric]
    if metric.startswith("energy_rank."):
        return f"energy rank {metric.split('.', 1)[1]}"
    return metric_label(metric)


def rope_comparison_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters,
    size: tuple[float, float],
) -> Figure | None:
    """One panel per metric: pre- and post-RoPE means over units and samples, min-max bands.

    The last panel is the relative change of the singular values. Several conditions are
    never pooled: the longest model/length condition is drawn.
    """
    occurrences = representative_occurrences(
        [item for item in occurrences if (item.result.get("rope_comparison") or {}).get("enabled")]
    )
    profiles = rope_comparison_profiles(occurrences, filters)
    if not profiles:
        return None
    metrics = list(dict.fromkeys(path.split(".", 1)[1] for path in profiles if "." in path))
    if SPECTRUM_CHANGE in profiles:
        metrics.append(SPECTRUM_CHANGE)
    columns = min(3, len(metrics))
    rows = math.ceil(len(metrics) / columns)
    figure, axes = plt.subplots(
        rows,
        columns,
        squeeze=False,
        figsize=(max(size[0], 4.2 * columns), max(size[1] * 0.75, 3.0) * rows),
    )
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for position, (axis, metric) in enumerate(zip(axes.flat, metrics, strict=False)):
        sides = (
            [(SPECTRUM_CHANGE, "relative change", "-", colors[2 % len(colors)])]
            if metric == SPECTRUM_CHANGE
            else [
                (f"{side}.{metric}", label, style, colors[index % len(colors)])
                for index, (side, label, style) in enumerate(_SIDES)
            ]
        )
        values: list[float] = []
        drawn: list[dict] = []
        for path, label, style, color in sides:
            series = sorted(profiles.get(path, []), key=lambda row: row["layer"])
            if not series:
                continue
            drawn.extend(series)
            x = np.asarray([row["layer"] for row in series], dtype=float)
            axis.plot(
                x,
                [row["mean"] for row in series],
                style,
                marker="o",
                markersize=3,
                color=color,
                label=label,
            )
            if any(row["count"] > 1 for row in series):
                axis.fill_between(
                    x,
                    [row["min"] for row in series],
                    [row["max"] for row in series],
                    color=color,
                    alpha=0.14,
                    linewidth=0,
                )
            values.extend(value for row in series for value in row["values"])
        if _use_log_scale(values):
            axis.set_yscale("log")
        _group_ticks(axis, drawn)
        axis.set_xlabel(depth_axis_label(occurrences))
        axis.set_ylabel(_label(metric))
        if position == 0 or metric == SPECTRUM_CHANGE:
            axis.legend(fontsize=7)
    for axis in list(axes.flat)[len(metrics) :]:
        axis.set_visible(False)
    first = next(iter(profiles.values()))[0]
    condition = condition_series_label(first["model"], first["sequence_length"])
    figure.suptitle(f"{target} · pre- vs post-RoPE · {condition} (mean, band = min-max)")
    return figure
