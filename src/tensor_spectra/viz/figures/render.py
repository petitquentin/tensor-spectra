"""Figure registry, building, and deterministic PNG/PGF file output."""

from __future__ import annotations

import re
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from tensor_spectra.viz.data import (
    ResultRun,
    TargetOccurrence,
    ViewFilters,
    VisualizationWarning,
    select_targets,
)
from tensor_spectra.viz.figures.approximation import approximation_figure
from tensor_spectra.viz.figures.comparison import target_comparison_figure
from tensor_spectra.viz.figures.heatmap import heatmap_figure
from tensor_spectra.viz.figures.inter_layer import inter_layer_figure
from tensor_spectra.viz.figures.norms import norms_figure
from tensor_spectra.viz.figures.ranks import rank_depth_figure, rank_length_figure
from tensor_spectra.viz.figures.spectra import (
    singular_value_ratio_depth_figure,
    singular_values_depth_figure,
    spectra_figure,
)
from tensor_spectra.viz.names import FIGURE_NAMES
from tensor_spectra.viz.style import apply_style, plt

_PER_TARGET_FIGURE_NAMES = tuple(name for name in FIGURE_NAMES if name != "target_comparison")


_BUILDERS = {
    "spectra": spectra_figure,
    "singular_values_depth": singular_values_depth_figure,
    "singular_value_ratio_depth": singular_value_ratio_depth_figure,
    "rank_depth": rank_depth_figure,
    "rank_length": rank_length_figure,
    "heatmap": heatmap_figure,
    "norms": norms_figure,
    "inter_layer": inter_layer_figure,
    "approximation": approximation_figure,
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
        if name == "target_comparison":
            raise ValueError("target_comparison requires grouped targets; use render_figures")
        raise ValueError(f"unknown figure name {name!r}; choose from {', '.join(FIGURE_NAMES)}")
    apply_style()
    active = filters or ViewFilters()
    builder = _BUILDERS[name]
    if name in {
        "spectra",
        "singular_values_depth",
        "singular_value_ratio_depth",
        "rank_depth",
        "heatmap",
        "norms",
    }:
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
        tasks = []
        for name in (name for name in selected if name in _PER_TARGET_FIGURE_NAMES):
            if name in {"singular_values_depth", "singular_value_ratio_depth"}:
                conditions: dict[tuple[str, int | None], list[TargetOccurrence]] = {}
                for occurrence in occurrences:
                    key = (occurrence.run.model, occurrence.sequence_length)
                    conditions.setdefault(key, []).append(occurrence)
                for (model, length), condition in sorted(
                    conditions.items(), key=lambda item: (item[0][0], item[0][1] or -1)
                ):
                    suffix = "static" if length is None else f"s{length}"
                    tasks.append((name, condition, f"__{_slug(model)}__{suffix}"))
            else:
                tasks.append((name, occurrences, ""))
        for name, condition, suffix in tasks:
            figure = build_figure(name, target, condition, filters=active, size=size)
            if figure is None:
                warnings.warn(
                    f"skipping {name} for {target}: required data is unavailable",
                    VisualizationWarning,
                    stacklevel=2,
                )
                continue
            path = destination / f"{_slug(target)}__{name}{suffix}.{format}"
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
    if "target_comparison" in selected:
        figure = target_comparison_figure(grouped, active, size)
        if figure is None:
            warnings.warn(
                "skipping target_comparison: at least two of queries.Q, kv_cache.K, "
                "and kv_cache.V with per-unit rank data are required",
                VisualizationWarning,
                stacklevel=2,
            )
        else:
            figure.tight_layout()
            path = destination / f"cross_target__target_comparison.{format}"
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
