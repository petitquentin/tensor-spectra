"""Pure explorer state, controls, overlays, export, and Plotly figure construction."""

from __future__ import annotations

import base64
import itertools
import json
import math
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.colors import qualitative
from plotly.subplots import make_subplots

from tensor_spectra.logging import ResultValidationError, upgrade_document, validate_document
from tensor_spectra.viz.data import (
    ResultRun,
    TargetOccurrence,
    ViewFilters,
    approximation_data,
    heatmap_data,
    inter_layer_data,
    norm_series,
    rank_depth_series,
    rank_length_series,
    select_targets,
    spectrum_series,
)

VIEW_NAMES = (
    "spectra",
    "rank_depth",
    "rank_length",
    "heatmap",
    "norms",
    "inter_layer",
    "approximation",
)
METRICS = (
    "effective_rank",
    "stable_rank",
    "energy_rank_0.95",
    "condition_number",
)
SERIES_NAMES = ("row", "column", "frobenius_error", "spectral_error", "whitened", "sqnr_db")
EXPORT_SIZE = (1400, 800)
_MAX_SPECTRUM_TRACES = 24
_PALETTE = qualitative.Plotly


class ExportError(RuntimeError):
    """A figure could not be exported in the requested format."""


@dataclass(frozen=True, slots=True)
class Series:
    """One (result, target) pair drawn in a view; overlays draw several."""

    label: str
    run: ResultRun
    target: str


def run_to_store(run: ResultRun) -> dict[str, Any]:
    return {"path": str(run.path), "document": run.document, "model": run.model}


def run_from_store(data: dict[str, Any]) -> ResultRun:
    document = data.get("document")
    if not isinstance(document, dict):
        raise ResultValidationError("explorer state does not contain a result document")
    validate_document(document)
    return ResultRun(Path(data.get("path") or "."), document, str(data.get("model") or "unknown"))


def decode_uploaded_result(contents: str, filename: str | None = None) -> ResultRun:
    """Decode a Dash upload data URL and validate its JSON schema."""
    try:
        _, encoded = contents.split(",", maxsplit=1)
        document = json.loads(base64.b64decode(encoded).decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ResultValidationError(f"cannot decode uploaded result: {exc}") from exc
    if not isinstance(document, dict):
        raise ResultValidationError("uploaded result root must be a JSON object")
    document = upgrade_document(document)
    validate_document(document)
    metadata = document["run"].get("model_metadata", {})
    configured = document["run"].get("config", {}).get("model", {}).get("hf_id")
    model = metadata.get("hf_id") or configured or "unknown-model"
    # Uploads arrive without their NPZ sidecar: anchor them under a directory that cannot exist
    # so sidecar references are reported missing instead of read from the server's cwd.
    name = Path(filename or "uploaded-result.json").name
    return ResultRun(Path("<uploaded>") / name, document, str(model))


def _identity(run: ResultRun) -> tuple[str, str, str]:
    metadata = run.document.get("run", {})
    return (
        str(run.path),
        str(metadata.get("config_hash")),
        json.dumps(metadata.get("timestamps"), sort_keys=True, default=str),
    )


class ResultLibrary:
    """Validated result documents of one explorer session, kept on the server.

    The browser only holds keys: documents are not shipped back and re-validated on every
    interaction, which matters once several runs are overlaid.
    """

    def __init__(self) -> None:
        self._runs: dict[str, ResultRun] = {}
        self._keys = itertools.count()

    def add(self, run: ResultRun) -> str:
        identity = _identity(run)
        for key, existing in self._runs.items():
            if _identity(existing) == identity:
                return key
        key = f"run-{next(self._keys)}"
        self._runs[key] = run
        return key

    def get(self, keys: Sequence[str] | None) -> list[ResultRun]:
        return [self._runs[key] for key in keys or () if key in self._runs]

    def clear(self) -> None:
        self._runs.clear()


def run_label(run: ResultRun) -> str:
    name = run.document.get("run", {}).get("run_name")
    return str(name) if name else run.path.stem


def unique_run_labels(runs: Sequence[ResultRun]) -> list[str]:
    """Run names, numbered when several loaded results share one."""
    labels = [run_label(run) for run in runs]
    counts = Counter(labels)
    seen: dict[str, int] = defaultdict(int)
    unique = []
    for label in labels:
        if counts[label] > 1:
            seen[label] += 1
            label = f"{label} [{seen[label]}]"
        unique.append(label)
    return unique


def _as_runs(runs: ResultRun | Sequence[ResultRun]) -> list[ResultRun]:
    return [runs] if isinstance(runs, ResultRun) else list(runs)


def _as_targets(targets: str | Sequence[str] | None) -> list[str]:
    if targets is None:
        return []
    return [targets] if isinstance(targets, str) else list(dict.fromkeys(targets))


def overlay_series(
    runs: ResultRun | Sequence[ResultRun], targets: str | Sequence[str] | None
) -> list[Series]:
    """Every selected (run, target) pair present in the results, labelled for a legend."""
    run_list = _as_runs(runs)
    target_list = _as_targets(targets)
    multi_run, multi_target = len(run_list) > 1, len(target_list) > 1
    series = []
    for label, run in zip(unique_run_labels(run_list), run_list, strict=True):
        present = select_targets([run])
        for target in target_list:
            if target in present:
                parts = ([label] if multi_run else []) + ([target] if multi_target else [])
                series.append(Series(" · ".join(parts) or target, run, target))
    return series


def control_options(
    runs: ResultRun | Sequence[ResultRun], target: str | Sequence[str] | None = None
) -> dict[str, Any]:
    """Return deterministic control values available in the selected results and targets."""
    run_list = _as_runs(runs)
    grouped = select_targets(run_list)
    targets = list(grouped)
    active = [name for name in _as_targets(target) if name in grouped] or targets[:1]
    lengths: set[int] = set()
    layers: set[int] = set()
    units: set[int] = set()
    for name in active:
        for occurrence in grouped[name]:
            if occurrence.sequence_length is not None:
                lengths.add(occurrence.sequence_length)
            for layer in occurrence.result.get("layers", []):
                layers.add(int(layer["layer"]))
                for unit in layer.get("units", []):
                    if unit.get("unit") is not None:
                        units.add(int(unit["unit"]))
    series = [
        select_targets([item.run]).get(item.target, []) for item in overlay_series(run_list, active)
    ]
    availability = {
        "spectra": any(spectrum_series(occurrences, limit=1) for occurrences in series),
        "rank_depth": any(rank_depth_series(occurrences) for occurrences in series),
        "rank_length": any(rank_length_series(occurrences) for occurrences in series),
        "heatmap": any(heatmap_data(occurrences) is not None for occurrences in series),
        "norms": any(norm_series(occurrences) for occurrences in series),
        "inter_layer": any(inter_layer_data(occurrences) is not None for occurrences in series),
        "approximation": any(approximation_data(occurrences) is not None for occurrences in series),
    }
    return {
        "runs": unique_run_labels(run_list),
        "targets": targets,
        "target": active[0] if active else None,
        "selected_targets": active,
        "sequence_lengths": sorted(lengths),
        "layers": sorted(layers),
        "units": sorted(units),
        "views": [view for view in VIEW_NAMES if availability[view]],
        "metrics": list(METRICS),
        "single_target": len(targets) <= 1,
    }


PRESET_KEY = "tensor_spectra_view_preset"
PRESET_VERSION = 1


class PresetError(ValueError):
    """A view preset could not be read or does not fit the loaded results."""


def _selection(values: Sequence[int] | None, available: Sequence[int]) -> list[int] | None:
    """``None`` (everything) when the selection is empty or covers every available value."""
    chosen = sorted(set(values or ()))
    return None if not chosen or chosen == sorted(available) else chosen


def view_preset(
    runs: ResultRun | Sequence[ResultRun],
    *,
    targets: Sequence[str],
    view: str | None,
    metric: str | None,
    sequence_lengths: Sequence[int] | None,
    layers: Sequence[int] | None,
    units: Sequence[int] | None,
    visible_series: Sequence[str] | None,
) -> dict[str, Any]:
    """The current view as a small JSON-ready preset, independent of the loaded files.

    Filters that select every available value are stored as ``null`` so the preset keeps
    meaning "all layers" on a model with more layers.
    """
    controls = control_options(runs, list(targets))
    return {
        PRESET_KEY: PRESET_VERSION,
        "targets": list(targets),
        "view": view,
        "metric": metric,
        "sequence_lengths": _selection(sequence_lengths, controls["sequence_lengths"]),
        "layers": _selection(layers, controls["layers"]),
        "units": _selection(units, controls["units"]),
        "visible_series": list(visible_series) if visible_series is not None else None,
    }


def _int_list(value: Any, name: str) -> list[int] | None:
    if value is None:
        return None
    if not isinstance(value, list) or not all(
        isinstance(item, int) and not isinstance(item, bool) for item in value
    ):
        raise PresetError(f"view preset field {name!r} must be a list of integers or null")
    return value


def read_view_preset(contents: str | bytes | dict[str, Any]) -> dict[str, Any]:
    """Parse a preset from a dict, JSON text, or a Dash upload data URL, checking its fields."""
    preset: Any = contents
    try:
        if isinstance(preset, str) and preset.startswith("data:"):
            preset = base64.b64decode(preset.split(",", maxsplit=1)[1])
        if isinstance(preset, (str, bytes)):
            preset = json.loads(preset)
    except (IndexError, ValueError) as exc:
        raise PresetError(f"cannot read view preset: {exc}") from exc
    if not isinstance(preset, dict) or preset.get(PRESET_KEY) != PRESET_VERSION:
        raise PresetError(
            f"not a TensorSpectra view preset (expected {PRESET_KEY}: {PRESET_VERSION})"
        )
    targets = preset.get("targets")
    if not isinstance(targets, list) or not targets or not all(isinstance(t, str) for t in targets):
        raise PresetError("view preset field 'targets' must be a non-empty list of names")
    series = preset.get("visible_series")
    if series is not None and (
        not isinstance(series, list) or not all(isinstance(item, str) for item in series)
    ):
        raise PresetError("view preset field 'visible_series' must be a list of names or null")
    for name in ("view", "metric"):
        if preset.get(name) is not None and not isinstance(preset[name], str):
            raise PresetError(f"view preset field {name!r} must be a string or null")
    return {
        PRESET_KEY: PRESET_VERSION,
        "targets": targets,
        "view": preset.get("view"),
        "metric": preset.get("metric"),
        "sequence_lengths": _int_list(preset.get("sequence_lengths"), "sequence_lengths"),
        "layers": _int_list(preset.get("layers"), "layers"),
        "units": _int_list(preset.get("units"), "units"),
        "visible_series": series,
    }


def apply_view_preset(
    preset: dict[str, Any], runs: ResultRun | Sequence[ResultRun]
) -> tuple[dict[str, Any], list[str]]:
    """Control values that reproduce ``preset`` on the loaded results, and what was dropped.

    Entries the results do not contain (a target, a view, a layer) are left out and named in
    the returned notes; a filter left empty falls back to every available value.
    """
    preset = read_view_preset(preset)
    available_targets = select_targets(_as_runs(runs))
    targets = [name for name in preset["targets"] if name in available_targets]
    notes = [f"target {name} is not loaded" for name in preset["targets"] if name not in targets]
    if not targets:
        raise PresetError("none of the preset's targets is in the loaded results")
    controls = control_options(runs, targets)

    def restrict(name: str, available: list[int]) -> list[int]:
        wanted = preset[name]
        if wanted is None:
            return available
        kept = [value for value in wanted if value in available]
        if len(kept) < len(wanted):
            missing = ", ".join(str(value) for value in wanted if value not in available)
            notes.append(f"{name.replace('_', ' ')} {missing} not available")
        return kept or available

    view = preset["view"]
    if view not in controls["views"]:
        if view is not None:
            notes.append(f"view {view} is not available")
        view = controls["views"][0] if controls["views"] else None
    metric = preset["metric"]
    if metric not in METRICS:
        if metric is not None:
            notes.append(f"metric {metric} is not available")
        metric = METRICS[0]
    series = preset["visible_series"]
    visible = list(SERIES_NAMES) if series is None else [n for n in series if n in SERIES_NAMES]
    values = {
        "targets": targets,
        "view": view,
        "metric": metric,
        "sequence_lengths": restrict("sequence_lengths", controls["sequence_lengths"]),
        "layers": restrict("layers", controls["layers"]),
        "units": restrict("units", controls["units"]),
        "visible_series": visible,
    }
    return values, notes


def target_selector_style(single_target: bool) -> dict[str, str]:
    return {"display": "none"} if single_target else {"display": "block"}


def empty_figure(message: str) -> go.Figure:
    figure = go.Figure()
    figure.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
    )
    figure.update_layout(
        template="plotly_white", xaxis={"visible": False}, yaxis={"visible": False}
    )
    return figure


def figure_to_pdf(
    figure: go.Figure | dict[str, Any], *, width: int = EXPORT_SIZE[0], height: int = EXPORT_SIZE[1]
) -> bytes:
    """Render a figure to PDF on the server (browsers can only export PNG and SVG)."""
    try:
        import kaleido  # noqa: F401
    except ImportError as exc:
        raise ExportError("PDF export needs Kaleido: pip install 'tensor-spectra[pdf]'") from exc
    try:
        return go.Figure(figure).to_image(format="pdf", width=width, height=height)
    except Exception as exc:  # Kaleido reports a missing browser with several error types.
        raise ExportError(
            f"PDF export failed ({exc}). Kaleido needs Chrome or Chromium: install one, "
            "or run plotly_get_chrome."
        ) from exc


def _filtered_occurrences(
    run: ResultRun,
    target: str,
    sequence_lengths: list[int] | None,
    layers: list[int] | None,
    units: list[int] | None,
) -> tuple[list[TargetOccurrence], ViewFilters]:
    filters = ViewFilters(
        targets=frozenset({target}),
        sequence_lengths=frozenset(sequence_lengths) if sequence_lengths else None,
        layers=frozenset(layers) if layers else None,
        units=frozenset(units) if units else None,
    )
    return select_targets([run], filters).get(target, []), filters


def _visible(name: str, visible_series: list[str] | None) -> bool:
    return not visible_series or name in visible_series


def _color(index: int) -> str:
    return _PALETTE[index % len(_PALETTE)]


@dataclass(frozen=True, slots=True)
class _Drawn:
    """A series with its filtered occurrences, as handed to a view builder."""

    series: Series
    occurrences: list[TargetOccurrence]
    filters: ViewFilters


_HEATMAP_METRICS = {
    "effective_rank": ("rank", "effective_entropy"),
    "stable_rank": ("rank", "stable"),
    "energy_rank_0.95": ("energy_rank", "0.95"),
    "condition_number": ("condition_number",),
}


def _spectra(drawn: list[_Drawn], metric: str, visible: list[str] | None) -> go.Figure | str:
    figure = make_subplots(rows=1, cols=2, subplot_titles=("Spectrum", "Cumulative energy"))
    overlay = len(drawn) > 1
    budget = max(1, _MAX_SPECTRUM_TRACES // len(drawn))
    for index, item in enumerate(drawn):
        for position, curve in enumerate(
            spectrum_series(item.occurrences, item.filters, limit=budget)
        ):
            unit_label = f"L{curve['layer']}/U{curve['unit']}"
            name = f"{item.series.label} {unit_label}" if overlay else unit_label
            style: dict[str, Any] = {
                "legendgroup": item.series.label if overlay else unit_label,
                "hovertemplate": f"{name}<br>index %{{x}}<br>%{{y:.4g}}<extra></extra>",
            }
            if overlay:
                style["line"] = {"color": _color(index)}
            indices = np.arange(1, len(curve["values"]) + 1)
            figure.add_trace(
                go.Scatter(
                    x=indices,
                    y=curve["values"],
                    name=item.series.label if overlay else name,
                    showlegend=not overlay or position == 0,
                    **style,
                ),
                row=1,
                col=1,
            )
            figure.add_trace(
                go.Scatter(x=indices, y=curve["energy"], name=name, showlegend=False, **style),
                row=1,
                col=2,
            )
    if not figure.data:
        return "Spectra are unavailable (summary-only result or missing sidecar)"
    figure.update_yaxes(type="log", title="Singular value", row=1, col=1)
    figure.update_yaxes(title="Energy", range=[0, 1.02], row=1, col=2)
    return figure


def _rank_depth(drawn: list[_Drawn], metric: str, visible: list[str] | None) -> go.Figure | str:
    figure = go.Figure()
    overlay = len(drawn) > 1
    for index, item in enumerate(drawn):
        points = rank_depth_series(item.occurrences, item.filters).get(metric)
        if not points:
            continue
        figure.add_trace(
            go.Scatter(
                x=[point[0] for point in points],
                y=[point[1] for point in points],
                mode="lines+markers",
                name=item.series.label if overlay else metric,
                line={"color": _color(index)} if overlay else None,
            )
        )
    if not figure.data:
        return f"Metric {metric} is unavailable"
    figure.update_xaxes(title="Layer")
    figure.update_yaxes(title=metric.replace("_", " "))
    return figure


def _rank_length(drawn: list[_Drawn], metric: str, visible: list[str] | None) -> go.Figure | str:
    figure = go.Figure()
    overlay = len(drawn) > 1
    for index, item in enumerate(drawn):
        points = rank_length_series(item.occurrences)
        if not points:
            continue
        figure.add_trace(
            go.Scatter(
                x=[point[0] for point in points],
                y=[point[1] for point in points],
                mode="lines+markers",
                name=item.series.label if overlay else "effective rank",
                line={"color": _color(index)} if overlay else None,
            )
        )
    if not figure.data:
        return "Rank-vs-length is unavailable for this target"
    figure.update_xaxes(title="Sequence length", type="log")
    figure.update_yaxes(title="Effective rank", type="log")
    return figure


def _grid(count: int) -> tuple[int, int]:
    columns = min(3, count)
    return math.ceil(count / columns), columns


def _heatmap(drawn: list[_Drawn], metric: str, visible: list[str] | None) -> go.Figure | str:
    panels = [
        (item.series.label, data)
        for item in drawn
        if (data := heatmap_data(item.occurrences, _HEATMAP_METRICS[metric], item.filters))
        is not None
    ]
    if not panels:
        return f"Heatmap metric {metric} is unavailable"
    if len(panels) == 1:
        data = panels[0][1]
        figure = go.Figure(
            go.Heatmap(z=data["matrix"], x=data["units"], y=data["layers"], colorbar_title=metric)
        )
        figure.update_xaxes(title="Unit")
        figure.update_yaxes(title="Layer")
        return figure
    # Heatmaps cannot be superposed: one panel per series, sharing one color scale.
    rows, columns = _grid(len(panels))
    figure = make_subplots(rows=rows, cols=columns, subplot_titles=[label for label, _ in panels])
    for index, (_, data) in enumerate(panels):
        row, column = divmod(index, columns)
        figure.add_trace(
            go.Heatmap(z=data["matrix"], x=data["units"], y=data["layers"], coloraxis="coloraxis"),
            row=row + 1,
            col=column + 1,
        )
    figure.update_xaxes(title="Unit")
    figure.update_yaxes(title="Layer")
    figure.update_layout(coloraxis={"colorbar": {"title": metric}})
    return figure


def _norms(drawn: list[_Drawn], metric: str, visible: list[str] | None) -> go.Figure | str:
    figure = go.Figure()
    overlay = len(drawn) > 1
    for index, item in enumerate(drawn):
        for name, values in norm_series(item.occurrences, item.filters).items():
            if not _visible(name, visible):
                continue
            figure.add_trace(
                go.Bar(
                    x=[value[0] for value in values],
                    y=[value[1] for value in values],
                    name=f"{item.series.label} {name} norms" if overlay else f"{name} norms",
                    marker={"color": _color(index), "opacity": 1.0 if name == "row" else 0.55}
                    if overlay
                    else None,
                )
            )
    if not figure.data:
        return "Norm summaries are unavailable"
    figure.update_yaxes(title="Mean norm")
    figure.update_layout(barmode="group")
    return figure


def _inter_layer(drawn: list[_Drawn], metric: str, visible: list[str] | None) -> go.Figure | str:
    panels = [
        (index, item.series.label, data)
        for index, item in enumerate(drawn)
        if (data := inter_layer_data(item.occurrences)) is not None
    ]
    if not panels:
        return "Inter-layer analysis is unavailable"
    if len(panels) == 1:
        data = panels[0][2]
        figure = make_subplots(rows=1, cols=2, subplot_titles=("Similarity", "Adjacent layers"))
        figure.add_trace(go.Heatmap(z=data["matrix"], colorbar_title="similarity"), row=1, col=1)
        figure.add_trace(
            go.Scatter(y=data.get("adjacent_curve", []), mode="lines+markers", name="adjacent"),
            row=1,
            col=2,
        )
        figure.update_xaxes(title="Layer", row=1, col=1)
        figure.update_yaxes(title="Layer", row=1, col=1)
        figure.update_xaxes(title="Layer pair", row=1, col=2)
        return figure
    # One similarity matrix per series; the adjacent-layer curves are superposed below.
    count = len(panels)
    figure = make_subplots(
        rows=2,
        cols=count,
        specs=[[{} for _ in panels], [{"colspan": count}, *([None] * (count - 1))]],
        subplot_titles=[*(label for _, label, _ in panels), "Adjacent layers"],
        vertical_spacing=0.14,
    )
    for column, (index, label, data) in enumerate(panels, start=1):
        figure.add_trace(
            go.Heatmap(z=data["matrix"], coloraxis="coloraxis", name=label), row=1, col=column
        )
        figure.update_xaxes(title="Layer", row=1, col=column)
        figure.update_yaxes(title="Layer", row=1, col=column)
        figure.add_trace(
            go.Scatter(
                y=data.get("adjacent_curve", []),
                mode="lines+markers",
                name=label,
                line={"color": _color(index)},
            ),
            row=2,
            col=1,
        )
    figure.update_xaxes(title="Layer pair", row=2, col=1)
    figure.update_layout(coloraxis={"colorbar": {"title": "similarity"}})
    return figure


def _approximation_curves(
    data: dict[str, Any], visible: list[str] | None
) -> list[tuple[int, str, str, Any, Any]]:
    """(subplot column, name, dash, x, y) of every curve one series contributes.

    Column 2 holds relative quantization errors; ``sqnr_db`` goes on its secondary axis.
    """
    curves = []
    low_rank = data.get("low_rank", {})
    for name, dash in (("frobenius_error", "solid"), ("spectral_error", "dash")):
        if name in low_rank and _visible(name, visible):
            curves.append((1, name, dash, low_rank.get("ranks", []), low_rank[name]))
    whitening = low_rank.get("whitening")
    if (
        isinstance(whitening, dict)
        and whitening.get("enabled")
        and "frobenius_error" in whitening
        and _visible("whitened", visible)
    ):
        ranks = whitening.get("ranks", low_rank.get("ranks", []))
        curves.append((1, "whitened frobenius_error", "dot", ranks, whitening["frobenius_error"]))
    quantization = data.get("quantization", {})
    for name, dash in (("frobenius_error", "solid"), ("sqnr_db", "dash")):
        if name in quantization and _visible(name, visible):
            curves.append(
                (2, f"quant {name}", dash, quantization.get("bits", []), quantization[name])
            )
    records = data.get("records", [])
    pareto = records[0].get("combined", {}).get("pareto", []) if records else []
    if pareto:
        curves.append(
            (
                3,
                "Pareto",
                "solid",
                [point["bits_per_value"] for point in pareto],
                [point["frobenius_error"] for point in pareto],
            )
        )
    return curves


def _approximation(drawn: list[_Drawn], metric: str, visible: list[str] | None) -> go.Figure | str:
    figure = make_subplots(
        rows=1,
        cols=3,
        specs=[[{}, {"secondary_y": True}, {}]],
        subplot_titles=("Low rank", "Quantization", "Combined Pareto"),
    )
    overlay = len(drawn) > 1
    found = False
    sqnr = False
    for index, item in enumerate(drawn):
        data = approximation_data(item.occurrences)
        if data is None:
            continue
        found = True
        color = {"color": _color(index)} if overlay else {}
        for column, name, dash, x, y in _approximation_curves(data, visible):
            # Decibels and relative errors do not share a scale.
            secondary = name == "quant sqnr_db"
            sqnr = sqnr or secondary
            figure.add_trace(
                go.Scatter(
                    x=x,
                    y=y,
                    mode="lines+markers",
                    name=f"{item.series.label} {name}" if overlay else name,
                    legendgroup=item.series.label if overlay else None,
                    line={**color, "dash": dash},
                ),
                row=1,
                col=column,
                secondary_y=secondary if column == 2 else None,
            )
    if not found:
        return "Approximation analysis is unavailable"
    figure.update_xaxes(title="Rank", row=1, col=1)
    figure.update_xaxes(title="Bits", row=1, col=2)
    figure.update_xaxes(title="Bits per original value", row=1, col=3)
    for column in (1, 3):
        figure.update_yaxes(title="Relative error", row=1, col=column)
    figure.update_yaxes(title="Relative error", row=1, col=2, secondary_y=False)
    if sqnr:
        figure.update_yaxes(title="SQNR (dB)", row=1, col=2, secondary_y=True, showgrid=False)
    return figure


_BUILDERS: dict[str, Callable[[list[_Drawn], str, list[str] | None], go.Figure | str]] = {
    "spectra": _spectra,
    "rank_depth": _rank_depth,
    "rank_length": _rank_length,
    "heatmap": _heatmap,
    "norms": _norms,
    "inter_layer": _inter_layer,
    "approximation": _approximation,
}


def build_figure(
    runs: ResultRun | Sequence[ResultRun],
    targets: str | Sequence[str],
    view: str,
    *,
    metric: str = "effective_rank",
    sequence_lengths: list[int] | None = None,
    layers: list[int] | None = None,
    units: list[int] | None = None,
    visible_series: list[str] | None = None,
) -> go.Figure:
    """Build the current Plotly view, overlaying every selected (run, target) pair."""
    if view not in VIEW_NAMES:
        return empty_figure(f"Unknown view: {view}")
    drawn = []
    for series in overlay_series(runs, targets):
        occurrences, filters = _filtered_occurrences(
            series.run, series.target, sequence_lengths, layers, units
        )
        if occurrences:
            drawn.append(_Drawn(series, occurrences, filters))
    if not drawn:
        return empty_figure("No data matches the current filters")
    figure = _BUILDERS[view](drawn, metric, visible_series)
    if isinstance(figure, str):
        return empty_figure(figure)
    view_title = view.replace("_", " ")
    if len(drawn) == 1:
        title = f"{drawn[0].series.target}: {view_title}"
    else:
        title = f"{view_title}: {', '.join(item.series.label for item in drawn)}"
    figure.update_layout(
        template="plotly_white",
        title=title,
        transition_duration=0,
        uirevision=f"{'|'.join(_as_targets(targets))}:{view}",
    )
    return figure
