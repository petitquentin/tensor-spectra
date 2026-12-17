"""Figure registry, building, and deterministic PNG/PGF figure and pgfplots table output."""

from __future__ import annotations

import re
import warnings
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from matplotlib.backends import backend_pgf
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.figure import Figure

from tensor_spectra.viz.data import (
    ROPE_TARGETS,
    ResultRun,
    TargetOccurrence,
    ViewFilters,
    VisualizationWarning,
    layer_spectra_profiles,
    layer_spectra_table,
    metric_depth_profiles,
    metric_depth_table,
    occupied_levels_profiles,
    occupied_levels_table,
    representative_occurrences,
    rope_comparison_profiles,
    rope_comparison_table,
    select_targets,
)
from tensor_spectra.viz.data.depth import BANDS, DEPTH_AXES
from tensor_spectra.viz.figures.approximation import approximation_figure, occupied_levels_figure
from tensor_spectra.viz.figures.comparison import target_comparison_figure
from tensor_spectra.viz.figures.depth import (
    DEFAULT_DEPTH_METRICS,
    layer_spectra_figure,
    metric_depth_figure,
)
from tensor_spectra.viz.figures.heatmap import heatmap_figure
from tensor_spectra.viz.figures.inter_layer import inter_layer_figure
from tensor_spectra.viz.figures.norms import norms_figure
from tensor_spectra.viz.figures.ranks import rank_depth_figure, rank_length_figure
from tensor_spectra.viz.figures.rope import rope_comparison_figure
from tensor_spectra.viz.figures.spectra import (
    condition_number_depth_figure,
    singular_values_depth_figure,
    spectra_figure,
)
from tensor_spectra.viz.names import FIGURE_NAMES, TABLE_FIGURE_NAMES
from tensor_spectra.viz.style import apply_style, plt

_PER_TARGET_FIGURE_NAMES = tuple(name for name in FIGURE_NAMES if name != "target_comparison")
# Drawn once per model/length condition rather than once per target.
_PER_CONDITION_FIGURE_NAMES = {
    "singular_values_depth",
    "condition_number_depth",
    "layer_spectra",
    "occupied_levels",
    "rope_comparison",
}


_BUILDERS = {
    "spectra": spectra_figure,
    "singular_values_depth": singular_values_depth_figure,
    "condition_number_depth": condition_number_depth_figure,
    "metric_depth": metric_depth_figure,
    "layer_spectra": layer_spectra_figure,
    "rank_depth": rank_depth_figure,
    "rank_length": rank_length_figure,
    "heatmap": heatmap_figure,
    "norms": norms_figure,
    "inter_layer": inter_layer_figure,
    "approximation": approximation_figure,
    "occupied_levels": occupied_levels_figure,
    "rope_comparison": rope_comparison_figure,
}


def build_figure(
    name: str,
    target: str,
    occurrences: Sequence[TargetOccurrence],
    *,
    filters: ViewFilters | None = None,
    size: tuple[float, float] = (8.0, 4.0),
    metrics: Sequence[str] | None = None,
    depth: str = "layer",
    band: str = "minmax",
) -> Figure | None:
    """Build one catalogue figure without writing it.

    ``metrics``, ``depth`` and ``band`` apply to ``metric_depth`` (see :func:`render_figures`).
    """
    if name not in _BUILDERS:
        if name == "target_comparison":
            raise ValueError("target_comparison requires grouped targets; use render_figures")
        raise ValueError(f"unknown figure name {name!r}; choose from {', '.join(FIGURE_NAMES)}")
    apply_style()
    active = filters or ViewFilters()
    builder = _BUILDERS[name]
    if name == "metric_depth":
        _check_depth_options(depth, band)
        figure = builder(
            target,
            occurrences,
            active,
            size,
            metrics=tuple(metrics or DEFAULT_DEPTH_METRICS),
            depth=depth,
            band=band,
        )
    elif name in {
        "spectra",
        "layer_spectra",
        "singular_values_depth",
        "condition_number_depth",
        "rank_depth",
        "heatmap",
        "norms",
        "occupied_levels",
        "rope_comparison",
    }:
        figure = builder(target, occurrences, active, size)
    else:
        figure = builder(target, occurrences, size)
    if figure is not None:
        figure.tight_layout()
    return figure


def _check_depth_options(depth: str, band: str) -> None:
    if depth not in DEPTH_AXES:
        raise ValueError(f"depth must be one of {', '.join(DEPTH_AXES)}")
    if band not in BANDS:
        raise ValueError(f"band must be one of {', '.join(BANDS)}")


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")


_TEX_SPECIALS = {
    "\\": r"\textbackslash{}",
    "{": r"\{",
    "}": r"\}",
    "_": r"\_",
    "%": r"\%",
    "&": r"\&",
    "#": r"\#",
    "^": r"\^{}",
    "~": r"\~{}",
    # Non-ASCII glyphs used in labels; pdflatex rejects Unicode it has no definition for.
    "\u2192": r"$\rightarrow$",
    "\u00b2": r"$^{2}$",
    "\u00b7": r"\textperiodcentered{}",
    "\u2014": "---",
    "\u2013": "--",
    "\u00d7": r"$\times$",
    "\u03c3": r"$\sigma$",
    "\u2264": r"$\leq$",
    "\u2265": r"$\geq$",
    "\u2248": r"$\approx$",
}


def tex_escape_text(text: str) -> str:
    """Escape LaTeX specials outside ``$...$`` math segments (math is passed through)."""
    parts = re.split(r"(?<!\\)(\$)", text)
    escaped: list[str] = []
    in_math = False
    for part in parts:
        if part == "$":
            in_math = not in_math
            escaped.append(part)
        elif in_math:
            escaped.append(part)
        else:
            escaped.append("".join(_TEX_SPECIALS.get(char, char) for char in part))
    return "".join(escaped)


class _AggMetricsRendererPgf(backend_pgf.RendererPgf):
    """PGF renderer that measures text with Agg instead of a LaTeX subprocess.

    Text metrics only position labels (layout already ran with Agg in ``tight_layout``);
    LaTeX typesets the text itself when the ``.pgf`` file is included.
    """

    def __init__(self, figure: Figure, fh: Any) -> None:
        super().__init__(figure, fh)
        self._agg = RendererAgg(
            max(int(figure.bbox.width), 1), max(int(figure.bbox.height), 1), figure.dpi
        )

    def get_text_width_height_descent(
        self, s: str, prop: Any, ismath: Any
    ) -> tuple[float, float, float]:
        return self._agg.get_text_width_height_descent(s, prop, ismath)

    def draw_text(
        self,
        gc: Any,
        x: float,
        y: float,
        s: str,
        prop: Any,
        angle: float,
        ismath: Any = False,
        mtext: Any = None,
    ) -> None:
        super().draw_text(gc, x, y, tex_escape_text(s), prop, angle, ismath, mtext)


@contextmanager
def _tex_free_pgf_backend() -> Iterator[None]:
    r"""Run Matplotlib's PGF backend without a TeX installation.

    The backend asks LaTeX for text metrics and probes whether ``\includegraphics`` works;
    use Agg metrics and ``\includegraphics`` (loaded by ``\usepackage{pgf}``) instead.
    """
    renderer = backend_pgf.RendererPgf
    inclusion = backend_pgf._get_image_inclusion_command
    backend_pgf.RendererPgf = _AggMetricsRendererPgf  # type: ignore[misc]
    backend_pgf._get_image_inclusion_command = lambda: r"\includegraphics"  # type: ignore[assignment]
    try:
        yield
    finally:
        backend_pgf.RendererPgf = renderer  # type: ignore[misc]
        backend_pgf._get_image_inclusion_command = inclusion


def _save(figure: Figure, path: Path, format: str, dpi: int) -> None:
    if format == "png":
        figure.savefig(path, dpi=dpi, metadata={"Software": "TensorSpectra", "Creation Time": None})
        return
    # Raster artists (heatmaps) are written next to the .pgf as <stem>-img<N>.png at ``dpi``.
    with _tex_free_pgf_backend():
        figure.savefig(path, backend="pgf", dpi=dpi)
    path.write_text(_self_contained_pgf(path.read_text(encoding="utf-8")), encoding="utf-8")


_PGF_HEADER = r"""%% TensorSpectra figure rendered by Matplotlib's PGF backend.
%% Include with \usepackage{pgf} and \input{<file>.pgf}; raster images (<file>-img<N>.png)
%% must be found from the including document (same directory, or use the import package).
\providecommand{\mathdefault}[1]{#1}%
"""


def _self_contained_pgf(text: str) -> str:
    r"""Make a Matplotlib ``.pgf`` compile with only ``\usepackage{pgf}`` and be portable.

    Matplotlib's header comments embed its LaTeX preamble, including absolute font paths of
    the local installation; tick labels need ``\mathdefault`` from that preamble.
    """
    start = text.index("\\begingroup%")
    return _PGF_HEADER + text[start:]


def _conditions(
    occurrences: Sequence[TargetOccurrence],
) -> list[tuple[tuple[str, int | None], list[TargetOccurrence]]]:
    """Occurrences grouped by model/length condition, in a deterministic order."""
    conditions: dict[tuple[str, int | None], list[TargetOccurrence]] = {}
    for occurrence in occurrences:
        key = (occurrence.run.model, occurrence.sequence_length)
        conditions.setdefault(key, []).append(occurrence)
    return sorted(conditions.items(), key=lambda item: (item[0][0], item[0][1] or -1))


def _condition_suffix(model: str, length: int | None) -> str:
    return f"__{_slug(model)}__{'static' if length is None else f's{length}'}"


def _write_tables(
    name: str,
    target: str,
    occurrences: Sequence[TargetOccurrence],
    destination: Path,
    filters: ViewFilters,
    metrics: Sequence[str],
) -> list[Path]:
    """Write the pgfplots tables of one table figure; one file per model/length condition."""
    written: list[Path] = []
    for (model, length), condition in _conditions(occurrences):
        header = [f"TensorSpectra {name}: target={target} model={model} length={length}"]
        files: list[tuple[str, str]] = []
        if name == "metric_depth":
            profiles = {
                metric: rows
                for metric in metrics
                if (rows := metric_depth_profiles(condition, metric, filters))
            }
            if profiles:
                header.append(f"metrics: {' '.join(profiles)}")
                files.append((name, metric_depth_table(profiles, header)))
        elif name == "occupied_levels":
            rows = occupied_levels_profiles(representative_occurrences(condition), filters)
            if rows:
                header.append(f"rank: {rows[0]['rank']}")
                files.append((name, occupied_levels_table(rows, header)))
        elif name == "rope_comparison":
            profiles = rope_comparison_profiles(condition, filters)
            if profiles:
                header.append(f"metrics: {' '.join(profiles)}")
                files.append((name, rope_comparison_table(profiles, header)))
        else:
            for kind, centered in (("layer_spectra", False), ("layer_spectra_centered", True)):
                rows = layer_spectra_profiles(condition, filters, centered=centered)
                if rows:
                    files.append((kind, layer_spectra_table(rows, header)))
        if not files:
            warnings.warn(
                f"skipping {name} table for {target} ({model}, {length}): "
                "required data is unavailable",
                VisualizationWarning,
                stacklevel=3,
            )
        for stem, text in files:
            path = destination / f"{_slug(target)}__{stem}{_condition_suffix(model, length)}.dat"
            path.write_text(text, encoding="utf-8")
            written.append(path)
    return written


def render_figures(
    runs: Sequence[ResultRun],
    output_dir: str | Path,
    *,
    format: str = "png",
    only: Sequence[str] | None = None,
    filters: ViewFilters | None = None,
    dpi: int = 200,
    size: tuple[float, float] = (9.0, 4.0),
    metrics: Sequence[str] | None = None,
    depth: str = "layer",
    band: str = "minmax",
) -> list[Path]:
    """Render selected catalogue figures per target and return written paths.

    ``metric_depth`` draws each metric path of ``metrics`` (default ``singular_values.1``;
    see :func:`tensor_spectra.viz.data.metric_value`) against ``depth`` (``layer`` index, or
    ``relative`` depth in [0, 1] to overlay models of different depths), as the mean over
    units and samples with a ``minmax`` or ``quantile`` (10-90%) band. ``format="dat"``
    writes the data of the table figures (``metric_depth``, ``layer_spectra``,
    ``occupied_levels``, ``rope_comparison``) as whitespace-separated tables for pgfplots
    instead of drawing them, one per condition.
    """
    if format not in {"png", "pgf", "dat"}:
        raise ValueError("figure format must be png, pgf or dat")
    _check_depth_options(depth, band)
    if format == "dat":
        selected = tuple(only) if only is not None else TABLE_FIGURE_NAMES
        unsupported = set(selected) - set(TABLE_FIGURE_NAMES)
        if unsupported:
            raise ValueError(
                f"format dat supports only {', '.join(TABLE_FIGURE_NAMES)}; "
                f"got {', '.join(sorted(unsupported))}"
            )
    else:
        selected = tuple(only) if only is not None else FIGURE_NAMES
        unknown = set(selected) - set(FIGURE_NAMES)
        if unknown:
            raise ValueError(f"unknown figures: {', '.join(sorted(unknown))}")
    active = filters or ViewFilters()
    depth_metrics = tuple(metrics or DEFAULT_DEPTH_METRICS)
    grouped = select_targets(runs, active)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for target, occurrences in grouped.items():
        # Only keys and queries carry a RoPE comparison: other targets are not warned about.
        names = [
            name
            for name in selected
            if name in _PER_TARGET_FIGURE_NAMES
            and (name != "rope_comparison" or target in ROPE_TARGETS)
        ]
        if format == "dat":
            for name in names:
                written.extend(
                    _write_tables(name, target, occurrences, destination, active, depth_metrics)
                )
            continue
        tasks = []
        for name in names:
            if name in _PER_CONDITION_FIGURE_NAMES:
                for (model, length), condition in _conditions(occurrences):
                    tasks.append((name, condition, _condition_suffix(model, length)))
            else:
                tasks.append((name, occurrences, ""))
        for name, condition, suffix in tasks:
            figure = build_figure(
                name,
                target,
                condition,
                filters=active,
                size=size,
                metrics=depth_metrics,
                depth=depth,
                band=band,
            )
            if figure is None:
                warnings.warn(
                    f"skipping {name} for {target}: required data is unavailable",
                    VisualizationWarning,
                    stacklevel=2,
                )
                continue
            path = destination / f"{_slug(target)}__{name}{suffix}.{format}"
            _save(figure, path, format, dpi)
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
            _save(figure, path, format, dpi)
            plt.close(figure)
            written.append(path)
    return written
