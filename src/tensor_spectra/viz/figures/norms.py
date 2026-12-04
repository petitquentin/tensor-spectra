"""Norm profiles across depth."""

from __future__ import annotations

from collections.abc import Sequence

from matplotlib.figure import Figure

from tensor_spectra.viz.data import (
    TargetOccurrence,
    ViewFilters,
    norm_depth_profiles,
    target_axes,
)
from tensor_spectra.viz.style import plt


def norms_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters,
    size: tuple[float, float],
) -> Figure | None:
    data = norm_depth_profiles(occurrences, filters)
    if data is None:
        return None
    rows, columns = target_axes(occurrences)
    profiles = data["profiles"]
    figure, axes = plt.subplots(1, 3, figsize=(max(size[0], 12), max(size[1], 4)))
    for axis, prefix, semantic in zip(axes[:2], ("row", "column"), (rows, columns), strict=True):
        for statistic, label in (("p50", "median"), ("p99", "p99"), ("max", "maximum")):
            values = profiles.get(f"{prefix}_{statistic}", [])
            if not values:
                continue
            axis.plot(
                [value["layer"] for value in values],
                [value["median"] for value in values],
                marker="o",
                markersize=3,
                label=label,
            )
        axis.set_xlabel("Layer")
        axis.set_ylabel(r"$\ell_2$ norm")
        axis.set_title(f"{semantic.title()} norm distribution")
        axis.legend(fontsize=7)

    for name, label in (
        ("row_tail_ratio", f"{rows} p99 / median"),
        ("column_tail_ratio", f"{columns} p99 / median"),
    ):
        values = profiles.get(name, [])
        if values:
            axes[2].plot(
                [value["layer"] for value in values],
                [value["median"] for value in values],
                marker="o",
                markersize=3,
                label=label,
            )
    outliers = profiles.get("column_outlier_fraction", [])
    outlier_axis = None
    if outliers:
        outlier_axis = axes[2].twinx()
        outlier_axis.plot(
            [value["layer"] for value in outliers],
            [value["median"] for value in outliers],
            color="#009E73",
            marker="s",
            markersize=3,
            label=f"{columns} outlier fraction",
        )
        outlier_axis.set_ylabel("Outlier fraction")
        outlier_axis.set_ylim(bottom=0)
    axes[2].axhline(1.0, color="black", linewidth=0.8, linestyle=":")
    axes[2].set_xlabel("Layer")
    axes[2].set_ylabel("p99 / median ratio")
    axes[2].set_title("Tail concentration and outliers")
    handles, labels = axes[2].get_legend_handles_labels()
    if outlier_axis is not None:
        outlier_handles, outlier_labels = outlier_axis.get_legend_handles_labels()
        handles += outlier_handles
        labels += outlier_labels
    axes[2].legend(handles, labels, fontsize=7)
    figure.suptitle(f"{target}: norm tails — {data['condition']}")
    return figure
