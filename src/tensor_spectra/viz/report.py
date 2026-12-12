"""Full figure report: every catalogue figure of several runs, in folders, with an index."""

from __future__ import annotations

import html
import json
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tensor_spectra.viz.data import ViewFilters, VisualizationWarning, load_results
from tensor_spectra.viz.figures.render import render_figures
from tensor_spectra.viz.names import FIGURE_NAMES, TABLE_FIGURE_NAMES

# metric_depth panels drawn by a report, one figure per family. Paths missing from a target
# (offset diagnostics of attention probabilities, centered spectra of weights) are dropped
# from its panels; a family with no stored path for a target is skipped for it.
METRIC_FAMILIES: dict[str, tuple[str, ...]] = {
    "singular_values": (
        "singular_values.1",
        "singular_values.2",
        "singular_values.10",
        "singular_values.32",
    ),
    "conditioning": (
        "condition_number",
        "sigma_ratios.2",
        "sigma_ratios.10",
        "sigma_ratios.32",
    ),
    "rank": (
        "rank.stable",
        "rank.effective_entropy",
        "energy_rank.0.9",
        "energy_rank.0.99",
        "rank.numerical.0.01",
    ),
    "norms": ("norms.spectral", "norms.frobenius", "norms.nuclear", "coherence.value"),
    "decay": ("decay.alpha", "decay.r2"),
    "offset": (
        "offset.mean_to_sigma1",
        "offset.mean_energy_fraction",
        "offset.cos_u1_ones",
        "offset.cos_v1_mean",
        "offset.bias.to_sigma1",
        "offset.bias.cos_u1",
        "offset.bias.cos_v1",
    ),
    "centered_spectrum": (
        "centered_spectrum.singular_values.1",
        "centered_spectrum.sigma_ratios.10",
        "centered_spectrum.energy_rank.0.95",
        "centered_spectrum.rank.effective_entropy",
    ),
}


@dataclass(slots=True)
class ReportOutcome:
    """Files written by :func:`render_report`, relative to its output directory."""

    figures: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    """Figure files per run, then per section (catalogue name or ``metric_depth/<family>``)."""
    tables: dict[str, list[str]] = field(default_factory=dict)
    """pgfplots tables per run."""
    skipped: dict[str, list[str]] = field(default_factory=dict)
    """Why figures were not drawn, per run (missing data for a target or condition)."""

    @property
    def figure_count(self) -> int:
        return sum(len(paths) for sections in self.figures.values() for paths in sections.values())


def _collect(skipped: list[str], caught: Sequence[warnings.WarningMessage], label: str) -> None:
    for warning in caught:
        if issubclass(warning.category, VisualizationWarning):
            skipped.append(f"{label}: {warning.message}" if label else str(warning.message))
        else:
            warnings.warn_explicit(
                warning.message, warning.category, warning.filename, warning.lineno
            )


def _render(
    runs: Sequence[Any],
    directory: Path,
    root: Path,
    skipped: list[str],
    label: str = "",
    **options: Any,
) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", VisualizationWarning)
        paths = render_figures(runs, directory, **options)
    _collect(skipped, caught, label)
    if not paths and directory.is_dir() and not any(directory.iterdir()):
        directory.rmdir()
    return [path.relative_to(root).as_posix() for path in paths]


def render_report(
    results: Mapping[str, str | Path],
    output_dir: str | Path,
    *,
    formats: Sequence[str] = ("png",),
    dpi: int = 150,
    tables: bool = True,
    filters: ViewFilters | None = None,
) -> ReportOutcome:
    """Render every catalogue figure of each named result into ``output_dir``.

    Figures go to ``figures/<run>/<figure>/`` (``metric_depth`` gets one folder per family of
    :data:`METRIC_FAMILIES`), pgfplots tables to ``tables/<run>/``. Figures whose data a run
    lacks are skipped and listed in the outcome, never raised.
    """
    root = Path(output_dir)
    outcome = ReportOutcome()
    all_metrics = tuple(dict.fromkeys(m for family in METRIC_FAMILIES.values() for m in family))
    for name, path in results.items():
        runs = load_results([path])
        sections: dict[str, list[str]] = {}
        skipped: list[str] = []
        base = root / "figures" / name
        for format in formats:
            for figure in FIGURE_NAMES:
                if figure == "metric_depth":
                    for family, metrics in METRIC_FAMILIES.items():
                        written = _render(
                            runs,
                            base / figure / family,
                            root,
                            skipped,
                            f"{figure}/{family}",
                            format=format,
                            only=[figure],
                            filters=filters,
                            dpi=dpi,
                            metrics=metrics,
                        )
                        if written:
                            sections.setdefault(f"{figure}/{family}", []).extend(written)
                    continue
                written = _render(
                    runs,
                    base / figure,
                    root,
                    skipped,
                    format=format,
                    only=[figure],
                    filters=filters,
                    dpi=dpi,
                )
                if written:
                    sections.setdefault(figure, []).extend(written)
        outcome.figures[name] = sections
        if tables:
            outcome.tables[name] = _render(
                runs,
                root / "tables" / name,
                root,
                skipped,
                format="dat",
                only=list(TABLE_FIGURE_NAMES),
                filters=filters,
                metrics=all_metrics,
            )
        # Each format repeats the same skips.
        outcome.skipped[name] = list(dict.fromkeys(skipped))
    return outcome


_STYLE = """
body { font-family: system-ui, sans-serif; margin: 2rem; color: #1d1d1f; background: #fff; }
h1 { margin-bottom: 0.2rem; } h2 { margin-top: 2.5rem; border-bottom: 1px solid #ccc; }
h3 { margin-top: 1.5rem; font-family: ui-monospace, monospace; font-size: 1rem; }
table { border-collapse: collapse; margin: 1rem 0; font-size: 0.9rem; }
td, th { border: 1px solid #ddd; padding: 0.3rem 0.6rem; text-align: left; vertical-align: top; }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr)); gap: 1rem; }
figure { margin: 0; } figure img { width: 100%; border: 1px solid #eee; }
figcaption { font-family: ui-monospace, monospace; font-size: 0.75rem; word-break: break-all; }
.muted { color: #666; } nav a { margin-right: 1rem; }
@media (prefers-color-scheme: dark) {
  body { background: #161618; color: #e8e8ea; } td, th { border-color: #444; }
  figure img { background: #fff; } .muted { color: #999; }
}
"""


def _cell(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return html.escape(", ".join(str(item) for item in value)) or "&ndash;"
    if isinstance(value, dict):
        return (
            "<br>".join(
                f"{html.escape(str(key))}: {html.escape(str(item))}" for key, item in value.items()
            )
            or "&ndash;"
        )
    return "&ndash;" if value is None else html.escape(str(value))


def write_index(
    output_dir: str | Path,
    summary: Mapping[str, Any],
    report: ReportOutcome | None,
) -> Path:
    """Write ``index.html`` (figure gallery) and ``summary.json`` into ``output_dir``.

    ``summary`` holds ``title`` and ``runs`` (name -> description, status, targets, ...);
    every run field is shown in the run table and kept in ``summary.json``.
    """
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    document = dict(summary)
    if report is not None:
        document["figures"] = report.figures
        document["tables"] = report.tables
        document["skipped_figures"] = report.skipped
    (root / "summary.json").write_text(
        json.dumps(document, indent=2, sort_keys=True, default=str), encoding="utf-8"
    )

    title = html.escape(str(summary.get("title", "TensorSpectra full analysis")))
    runs: Mapping[str, Mapping[str, Any]] = summary.get("runs", {})
    columns = sorted({key for run in runs.values() for key in run})
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        f"<title>{title}</title><style>{_STYLE}</style></head><body>",
        f"<h1>{title}</h1>",
    ]
    for key, value in summary.items():
        if key not in {"title", "runs"}:
            parts.append(f"<div class='muted'>{html.escape(key)}: {_cell(value)}</div>")
    parts.append("<h2>Runs</h2><table><tr><th>run</th>")
    parts.extend(f"<th>{html.escape(column)}</th>" for column in columns)
    parts.append("</tr>")
    for name, run in runs.items():
        parts.append(f"<tr><td><a href='#{html.escape(name)}'>{html.escape(name)}</a></td>")
        parts.extend(f"<td>{_cell(run.get(column))}</td>" for column in columns)
        parts.append("</tr>")
    parts.append("</table>")
    if report is not None:
        parts.append(f"<p>{report.figure_count} figures, ")
        parts.append(f"{sum(len(paths) for paths in report.tables.values())} pgfplots tables.</p>")
        for name, sections in report.figures.items():
            parts.append(f"<h2 id='{html.escape(name)}'>{html.escape(name)}</h2><nav>")
            parts.extend(
                f"<a href='#{html.escape(name)}--{html.escape(section)}'>{html.escape(section)}</a>"
                for section in sections
            )
            parts.append("</nav>")
            for section, paths in sections.items():
                parts.append(
                    f"<h3 id='{html.escape(name)}--{html.escape(section)}'>"
                    f"{html.escape(section)} <span class='muted'>({len(paths)})</span></h3>"
                    "<div class='grid'>"
                )
                for path in paths:
                    link = html.escape(path)
                    caption = html.escape(Path(path).name)
                    if path.endswith(".png"):
                        parts.append(
                            f"<figure><a href='{link}'><img src='{link}' loading='lazy' "
                            f"alt='{caption}'></a><figcaption>{caption}</figcaption></figure>"
                        )
                    else:
                        parts.append(f"<figure><a href='{link}'>{caption}</a></figure>")
                parts.append("</div>")
            tables = report.tables.get(name) or []
            if tables:
                parts.append(f"<h3>pgfplots tables ({len(tables)})</h3><ul>")
                parts.extend(
                    f"<li><a href='{html.escape(path)}'>{html.escape(Path(path).name)}</a></li>"
                    for path in tables
                )
                parts.append("</ul>")
            skipped = report.skipped.get(name) or []
            if skipped:
                parts.append(f"<details><summary>{len(skipped)} skipped figures</summary><ul>")
                parts.extend(f"<li>{html.escape(message)}</li>" for message in skipped)
                parts.append("</ul></details>")
    parts.append("</body></html>")
    path = root / "index.html"
    path.write_text("".join(parts), encoding="utf-8")
    return path
