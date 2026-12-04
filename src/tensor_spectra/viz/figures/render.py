"""Figure registry, building, and deterministic PNG/PGF file output."""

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
