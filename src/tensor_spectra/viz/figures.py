"""Static figure catalogue and deterministic PNG/PGF rendering."""

from __future__ import annotations

import os
import re
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", "/tmp/tensor_spectra-matplotlib")

from matplotlib.figure import Figure

from tensor_spectra.viz.data import (
    ResultRun,
    TargetOccurrence,
    ViewFilters,
    VisualizationWarning,
    approximation_data,
    heatmap_data,
    inter_layer_data,
    norm_series,
    rank_depth_series,
    rank_length_series,
    select_targets,
    spectrum_series,
    target_axes,
)
from tensor_spectra.viz.style import apply_style, plt

FIGURE_NAMES = (
    "spectra",
    "rank_depth",
    "rank_length",
    "heatmap",
    "norms",
    "inter_layer",
    "approximation",
)


def _line(axis: Any, points: Sequence[tuple[float, float]], label: str, **kwargs: Any) -> None:
    if points:
        axis.plot(
            [point[0] for point in points], [point[1] for point in points], label=label, **kwargs
        )


def _spectra_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters,
    size: tuple[float, float],
) -> Figure | None:
    series = spectrum_series(occurrences, filters)
    if not series:
        return None
    rows, columns = target_axes(occurrences)
    figure, axes = plt.subplots(1, 2, figsize=size)
    for item in series[:12]:
        label = f"L{item['layer']}/U{item['unit']}"
        x = np.arange(1, len(item["values"]) + 1)
        axes[0].plot(x, item["values"], label=label)
        axes[1].plot(x, item["energy"], label=label)
    axes[0].set_yscale("log")
    axes[0].set_xlabel(f"Singular-value index ({rows} x {columns})")
    axes[0].set_ylabel("Singular value")
    axes[1].set_xlabel(f"Retained rank ({rows} x {columns})")
    axes[1].set_ylabel("Cumulative energy")
    axes[1].set_ylim(0, 1.02)
    axes[0].legend(fontsize=6)
    figure.suptitle(f"{target}: spectra")
    return figure


def _rank_depth_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters,
    size: tuple[float, float],
) -> Figure | None:
    series = rank_depth_series(occurrences, filters)
    if not series:
        return None
    figure, axis = plt.subplots(figsize=size)
    for name, points in series.items():
        _line(axis, points, name.replace("_", " "), marker="o")
    axis.set_xlabel("Layer")
    axis.set_ylabel("Rank / condition metric")
    axis.legend(fontsize=7)
    axis.set_title(f"{target}: rank by depth")
    return figure


def _rank_length_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    size: tuple[float, float],
) -> Figure | None:
    series = rank_length_series(occurrences)
    if not series:
        return None
    figure, axis = plt.subplots(figsize=size)
    _line(axis, series, "effective rank", marker="o")
    if all(point[0] > 0 and point[1] > 0 for point in series):
        axis.set_xscale("log")
        axis.set_yscale("log")
    axis.set_xlabel("Sequence length")
    axis.set_ylabel("Effective rank")
    axis.set_title(f"{target}: rank vs sequence length")
    return figure


def _heatmap_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters,
    size: tuple[float, float],
) -> Figure | None:
    data = heatmap_data(occurrences, filters=filters)
    if data is None:
        return None
    figure, axis = plt.subplots(figsize=size)
    image = axis.imshow(data["matrix"], aspect="auto", interpolation="nearest", cmap="viridis")
    axis.set_xticks(range(len(data["units"])), data["units"])
    axis.set_yticks(range(len(data["layers"])), data["layers"])
    axis.set_xlabel("Unit")
    axis.set_ylabel("Layer")
    axis.set_title(f"{target}: effective-rank heatmap")
    figure.colorbar(image, ax=axis, label="Effective rank")
    return figure


def _norms_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters,
    size: tuple[float, float],
) -> Figure | None:
    data = norm_series(occurrences, filters)
    if not data:
        return None
    rows, columns = target_axes(occurrences)
    figure, axes = plt.subplots(1, 2, figsize=size)
    for axis, name, semantic in zip(axes, ("row", "column"), (rows, columns), strict=True):
        values = data.get(name, [])
        axis.bar(range(len(values)), [value for _, value in values])
        axis.set_xlabel(f"{semantic} groups")
        axis.set_ylabel(f"Mean {semantic} norm")
        axis.set_title(f"{name.title()} norms")
    figure.suptitle(f"{target}: norm summaries")
    return figure


def _inter_layer_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    size: tuple[float, float],
) -> Figure | None:
    data = inter_layer_data(occurrences)
    if data is None:
        return None
    figure, axes = plt.subplots(1, 3, figsize=size)
    matrix = np.asarray(data["matrix"], dtype=float)
    image = axes[0].imshow(matrix, vmin=0, vmax=1, cmap="viridis", interpolation="nearest")
    axes[0].set_xlabel("Layer")
    axes[0].set_ylabel("Layer")
    axes[0].set_title(str(data.get("measure", "similarity")))
    figure.colorbar(image, ax=axes[0], fraction=0.046)
    adjacent = data.get("adjacent_curve", [])
    axes[1].plot(range(len(adjacent)), adjacent, marker="o")
    axes[1].set_xlabel("Layer pair L to L+1")
    axes[1].set_ylabel("Similarity")
    axes[1].set_title("Adjacent layers")
    linkage = data.get("clustering", {}).get("linkage", [])
    axes[2].plot(range(len(linkage)), [row[2] for row in linkage], marker="o")
    axes[2].set_xlabel("Merge step")
    axes[2].set_ylabel("Linkage distance")
    axes[2].set_title("Dendrogram linkage")
    figure.suptitle(f"{target}: inter-layer structure")
    return figure


def _approximation_figure(
    target: str,
    occurrences: Sequence[TargetOccurrence],
    size: tuple[float, float],
) -> Figure | None:
    data = approximation_data(occurrences)
    if data is None:
        return None
    figure, axes = plt.subplots(1, 3, figsize=size)
    low_rank = data.get("low_rank", {})
    ranks = low_rank.get("ranks", [])
    for key in ("frobenius_error", "spectral_error"):
        if key in low_rank:
            axes[0].plot(ranks, low_rank[key], marker="o", label=key.replace("_", " "))
    axes[0].set_xlabel("Retained rank")
    axes[0].set_ylabel("Relative error")
    axes[0].set_title("Low rank")
    axes[0].legend(fontsize=6)
    quantization = data.get("quantization", {})
    bits = quantization.get("bits", [])
    if quantization.get("frobenius_error"):
        axes[1].plot(bits, quantization["frobenius_error"], marker="o", label="error")
    axes[1].set_xlabel("Bits")
    axes[1].set_ylabel("Relative Frobenius error")
    axes[1].set_title(f"Quantization ({quantization.get('granularity', '')})")
    combined = data.get("records", [{}])[0].get("combined", {}) if data.get("records") else {}
    pareto = combined.get("pareto", [])
    if pareto:
        axes[2].plot(
            [point["bits_per_value"] for point in pareto],
            [point["frobenius_error"] for point in pareto],
            marker="o",
        )
    axes[2].set_xlabel("Bits per original value")
    axes[2].set_ylabel("Relative error")
    axes[2].set_title("Combined Pareto")
    figure.suptitle(f"{target}: approximation")
    return figure


_BUILDERS = {
    "spectra": _spectra_figure,
    "rank_depth": _rank_depth_figure,
    "rank_length": _rank_length_figure,
    "heatmap": _heatmap_figure,
    "norms": _norms_figure,
    "inter_layer": _inter_layer_figure,
    "approximation": _approximation_figure,
}


def build_figure(
    name: str,
    target: str,
    occurrences: Sequence[TargetOccurrence],
    *,
    filters: ViewFilters | None = None,
    size: tuple[float, float] = (8.0, 4.0),
) -> Figure | None:
    """Build one catalogue figure without writing it."""
    if name not in _BUILDERS:
        raise ValueError(f"unknown figure name {name!r}; choose from {', '.join(FIGURE_NAMES)}")
    apply_style()
    active = filters or ViewFilters()
    builder = _BUILDERS[name]
    if name in {"spectra", "rank_depth", "heatmap", "norms"}:
        figure = builder(target, occurrences, active, size)
    else:
        figure = builder(target, occurrences, size)
    if figure is not None:
        figure.tight_layout()
    return figure


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


def _write_pgf(figure: Figure, path: Path) -> None:
    """Write deterministic, TeX-engine-independent PGF paths from Matplotlib lines."""
    lines = [
        "% TensorSpectra deterministic PGF",
        r"\begingroup",
        r"\begin{pgfpicture}",
        r"\pgfpathrectangle{\pgfpoint{0cm}{0cm}}{\pgfpoint{12cm}{7cm}}",
        r"\pgfusepath{stroke}",
    ]
    axis_count = max(len(figure.axes), 1)
    for axis_index, axis in enumerate(figure.axes):
        lines.append(f"% axis {axis_index}: {axis.get_title()}")
        lines.append(f"% xlabel: {axis.get_xlabel()}")
        lines.append(f"% ylabel: {axis.get_ylabel()}")
        left = 0.5 + axis_index * (11 / axis_count)
        width = 10 / axis_count
        for plotted in axis.lines:
            x = np.asarray(plotted.get_xdata(), dtype=float)
            y = np.asarray(plotted.get_ydata(), dtype=float)
            finite = np.isfinite(x) & np.isfinite(y)
            x, y = x[finite], y[finite]
            if not len(x):
                continue
            x_range = np.ptp(x) or 1.0
            y_range = np.ptp(y) or 1.0
            normalized_x = left + width * (x - x.min()) / x_range
            normalized_y = 0.5 + 5.8 * (y - y.min()) / y_range
            lines.append(
                rf"\pgfpathmoveto{{\pgfpoint{{{normalized_x[0]:.6f}cm}}{{{normalized_y[0]:.6f}cm}}}}"
            )
            lines.extend(
                rf"\pgfpathlineto{{\pgfpoint{{{x_value:.6f}cm}}{{{y_value:.6f}cm}}}}"
                for x_value, y_value in zip(normalized_x[1:], normalized_y[1:], strict=True)
            )
            lines.append(r"\pgfusepath{stroke}")
    lines.extend((r"\end{pgfpicture}", r"\endgroup", ""))
    path.write_text("\n".join(lines), encoding="utf-8")


def render_figures(
    runs: Sequence[ResultRun],
    output_dir: str | Path,
    *,
    format: str = "png",
    only: Sequence[str] | None = None,
    filters: ViewFilters | None = None,
    dpi: int = 200,
    size: tuple[float, float] = (9.0, 4.0),
) -> list[Path]:
    """Render selected catalogue figures per target and return written paths."""
    if format not in {"png", "pgf"}:
        raise ValueError("figure format must be png or pgf")
    selected = tuple(only) if only is not None else FIGURE_NAMES
    unknown = set(selected) - set(FIGURE_NAMES)
    if unknown:
        raise ValueError(f"unknown figures: {', '.join(sorted(unknown))}")
    active = filters or ViewFilters()
    grouped = select_targets(runs, active)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for target, occurrences in grouped.items():
        for name in selected:
            figure = build_figure(name, target, occurrences, filters=active, size=size)
            if figure is None:
                warnings.warn(
                    f"skipping {name} for {target}: required data is unavailable",
                    VisualizationWarning,
                    stacklevel=2,
                )
                continue
            path = destination / f"{_slug(target)}__{name}.{format}"
            if format == "png":
                figure.savefig(
                    path,
                    dpi=dpi,
                    metadata={"Software": "TensorSpectra", "Creation Time": None},
                )
            else:
                _write_pgf(figure, path)
            plt.close(figure)
            written.append(path)
    return written
