"""Rank descriptors versus depth and versus sequence length."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from matplotlib.figure import Figure

from tensor_spectra.viz.data import (
    TargetOccurrence,
    ViewFilters,
    depth_axis_label,
    rank_depth_profiles,
    rank_length_profiles,
)
from tensor_spectra.viz.figures.common import plot_profile, short_model
from tensor_spectra.viz.style import plt


def rank_depth_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters,
    size: tuple[float, float],
) -> Figure | None:
    profiles = rank_depth_profiles(occurrences, filters)
    if not profiles:
        return None
    figure, axes = plt.subplots(2, 2, figsize=(max(size[0], 10), max(size[1], 6)))
    specifications = (
        ("effective_rank", "Effective-rank fraction", "Fraction of maximum rank"),
        ("energy_rank_0.95", "95%-energy-rank fraction", "Fraction of maximum rank"),
        ("stable_rank", "Stable rank", "Stable rank"),
        ("condition_number", "Condition number", r"$\sigma_1/\sigma_r$"),
    )
    for axis, (name, title, ylabel) in zip(axes.flat, specifications, strict=True):
        rows = profiles.get(name, [])
        if not rows:
            axis.text(0.5, 0.5, "Unavailable", ha="center", va="center", transform=axis.transAxes)
            axis.set_axis_off()
            continue
        plot_profile(axis, rows, x_key="layer", representative_lengths=True)
        axis.set_xlabel(depth_axis_label(occurrences))
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        if name in {"effective_rank", "energy_rank_0.95"}:
            axis.set_ylim(0, 1.02)
        elif name == "condition_number":
            axis.set_yscale("log")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        figure.legend(
            handles, labels, loc="outside lower center", ncol=min(3, len(handles)), fontsize=7
        )
        figure.subplots_adjust(bottom=0.16)
    figure.suptitle(f"{target}: spectral rank by depth (median and 10-90% range)")
    return figure


def rank_length_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    size: tuple[float, float],
) -> Figure | None:
    profiles = rank_length_profiles(occurrences)
    if not profiles:
        return None
    figure, axes = plt.subplots(1, 3, figsize=(max(size[0], 12), max(size[1], 4)))
    specifications = (
        ("effective_rank_fraction", "Effective-rank fraction", "Fraction of maximum rank"),
        ("energy_rank_0.95_fraction", "95%-energy-rank fraction", "Fraction of maximum rank"),
        ("stable_rank", "Stable rank", "Stable rank"),
    )
    for axis, (name, title, ylabel) in zip(axes, specifications, strict=True):
        rows = profiles.get(name, [])
        if not rows:
            axis.text(0.5, 0.5, "Unavailable", ha="center", va="center", transform=axis.transAxes)
            axis.set_axis_off()
            continue
        # Length profiles are grouped by model; the length itself is the x coordinate.
        model_rows: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            model_rows.setdefault(str(row["model"]), []).append(row)
        for model, values in sorted(model_rows.items()):
            values.sort(key=lambda item: item["sequence_length"])
            x = np.asarray([value["sequence_length"] for value in values], dtype=float)
            median = np.asarray([value["median"] for value in values], dtype=float)
            lower = np.asarray([value["q10"] for value in values], dtype=float)
            upper = np.asarray([value["q90"] for value in values], dtype=float)
            (line,) = axis.plot(x, median, marker="o", label=short_model(model))
            axis.fill_between(x, lower, upper, color=line.get_color(), alpha=0.14, linewidth=0)
        axis.set_xscale("log")
        axis.set_xlabel("Sequence length")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        if name.endswith("_fraction"):
            axis.set_ylim(0, 1.02)
    axes[0].legend(fontsize=7, title="Model")
    figure.suptitle(f"{target}: rank saturation (median and 10-90% across layers/units)")
    return figure
