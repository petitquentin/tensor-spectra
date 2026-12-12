"""Layer x unit metric heatmaps."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from matplotlib.figure import Figure

from tensor_spectra.viz.data import (
    TargetOccurrence,
    ViewFilters,
    depth_axis_label,
    heatmap_data,
)
from tensor_spectra.viz.style import plt


def heatmap_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters,
    size: tuple[float, float],
) -> Figure | None:
    specifications = (
        (("rank", "effective_entropy"), True, "Effective-rank fraction", None),
        (("energy_rank", "0.95"), True, "95%-energy-rank fraction", None),
        (("rank", "stable"), False, "Stable rank", None),
        (("condition_number",), False, r"$\log_{10}$ condition number", "log10"),
        (("decay", "alpha"), False, "Spectral-decay exponent", None),
        (("decay", "r2"), False, r"Decay fit $R^2$", None),
    )
    panels = [
        (heatmap_data(occurrences, path, filters, normalize_rank=normalize), title, transform)
        for path, normalize, title, transform in specifications
    ]
    available = [data for data, _, _ in panels if data is not None]
    if not available:
        return None
    figure, axes = plt.subplots(2, 3, figsize=(max(size[0], 13), max(size[1], 7)))
    for axis, (data, title, transform) in zip(axes.flat, panels, strict=True):
        if data is None:
            axis.text(0.5, 0.5, "Unavailable", ha="center", va="center", transform=axis.transAxes)
            axis.set_axis_off()
            continue
        matrix = np.asarray(data["matrix"], dtype=float)
        if transform == "log10":
            matrix = np.log10(np.where(matrix > 0, matrix, np.nan))
        image = axis.imshow(matrix, aspect="auto", interpolation="nearest", cmap="viridis")
        units = data["units"]
        unit_step = max(1, int(np.ceil(len(units) / 16)))
        unit_positions = range(0, len(units), unit_step)
        axis.set_xticks(list(unit_positions), [units[index] for index in unit_positions])
        axis.set_yticks(range(len(data["layers"])), data["layers"])
        axis.set_xlabel("Unit")
        axis.set_ylabel(depth_axis_label(occurrences))
        axis.set_title(title)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle(f"{target}: layer x unit spectral maps - {available[0]['condition']}")
    return figure
