"""Pure explorer state, controls, and Plotly figure construction."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from tensor_spectra.logging import ResultValidationError, validate_document
from tensor_spectra.viz.data import (
    ResultRun,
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
    validate_document(document)
    metadata = document["run"].get("model_metadata", {})
    configured = document["run"].get("config", {}).get("model", {}).get("hf_id")
    model = metadata.get("hf_id") or configured or "unknown-model"
    return ResultRun(Path(filename or "uploaded-result.json"), document, str(model))


def control_options(run: ResultRun, target: str | None = None) -> dict[str, Any]:
    """Return deterministic control values available in one result document."""
    grouped = select_targets([run])
    targets = list(grouped)
    active_target = target if target in grouped else (targets[0] if targets else None)
    occurrences = grouped.get(active_target, []) if active_target else []
    lengths = sorted(
        {item.sequence_length for item in occurrences if item.sequence_length is not None}
    )
    layers: set[int] = set()
    units: set[int] = set()
    for occurrence in occurrences:
        for layer in occurrence.result.get("layers", []):
            layers.add(int(layer["layer"]))
            for unit in layer.get("units", []):
                if unit.get("unit") is not None:
                    units.add(int(unit["unit"]))
    availability = {
        "spectra": bool(spectrum_series(occurrences)),
        "rank_depth": bool(rank_depth_series(occurrences)),
        "rank_length": bool(rank_length_series(occurrences)),
        "heatmap": heatmap_data(occurrences) is not None,
        "norms": bool(norm_series(occurrences)),
        "inter_layer": inter_layer_data(occurrences) is not None,
        "approximation": approximation_data(occurrences) is not None,
    }
    available_views = [view for view in VIEW_NAMES if availability[view]]
    return {
        "targets": targets,
        "target": active_target,
        "sequence_lengths": lengths,
        "layers": sorted(layers),
        "units": sorted(units),
        "views": available_views,
        "metrics": list(METRICS),
        "single_target": len(targets) <= 1,
    }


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


def _filtered_occurrences(
    run: ResultRun,
    target: str,
    sequence_lengths: list[int] | None,
    layers: list[int] | None,
    units: list[int] | None,
) -> tuple[list[Any], ViewFilters]:
    filters = ViewFilters(
        targets=frozenset({target}),
        sequence_lengths=frozenset(sequence_lengths) if sequence_lengths else None,
        layers=frozenset(layers) if layers else None,
        units=frozenset(units) if units else None,
    )
    return select_targets([run], filters).get(target, []), filters


def _visible(name: str, visible_series: list[str] | None) -> bool:
    return not visible_series or name in visible_series


def build_figure(
    run: ResultRun,
    target: str,
    view: str,
    *,
    metric: str = "effective_rank",
    sequence_lengths: list[int] | None = None,
    layers: list[int] | None = None,
    units: list[int] | None = None,
    visible_series: list[str] | None = None,
) -> go.Figure:
    """Build the current reactive Plotly view from explicit in-memory state."""
    if view not in VIEW_NAMES:
        return empty_figure(f"Unknown view: {view}")
    occurrences, filters = _filtered_occurrences(run, target, sequence_lengths, layers, units)
    if not occurrences:
        return empty_figure("No data matches the current filters")

    figure: go.Figure
    if view == "spectra":
        series = spectrum_series(occurrences, filters)
        if not series:
            return empty_figure("Spectra are unavailable (summary-only result or missing sidecar)")
        figure = make_subplots(rows=1, cols=2, subplot_titles=("Spectrum", "Cumulative energy"))
        for item in series[:24]:
            label = f"L{item['layer']}/U{item['unit']}"
            indices = np.arange(1, len(item["values"]) + 1)
            figure.add_trace(
                go.Scatter(x=indices, y=item["values"], name=label, legendgroup=label),
                row=1,
                col=1,
            )
            figure.add_trace(
                go.Scatter(
                    x=indices,
                    y=item["energy"],
                    name=label,
                    legendgroup=label,
                    showlegend=False,
                ),
                row=1,
                col=2,
            )
        figure.update_yaxes(type="log", title="Singular value", row=1, col=1)
        figure.update_yaxes(title="Energy", range=[0, 1.02], row=1, col=2)
    elif view == "rank_depth":
        data = rank_depth_series(occurrences, filters)
        if metric not in data:
            return empty_figure(f"Metric {metric} is unavailable")
        figure = go.Figure(
            go.Scatter(
                x=[point[0] for point in data[metric]],
                y=[point[1] for point in data[metric]],
                mode="lines+markers",
                name=metric,
            )
        )
        figure.update_xaxes(title="Layer")
        figure.update_yaxes(title=metric.replace("_", " "))
    elif view == "rank_length":
        data = rank_length_series(occurrences)
        if not data:
            return empty_figure("Rank-vs-length is unavailable for this target")
        figure = go.Figure(
            go.Scatter(
                x=[point[0] for point in data],
                y=[point[1] for point in data],
                mode="lines+markers",
                name="effective rank",
            )
        )
        figure.update_xaxes(title="Sequence length", type="log")
        figure.update_yaxes(title="Effective rank", type="log")
    elif view == "heatmap":
        metric_paths = {
            "effective_rank": ("rank", "effective_entropy"),
            "stable_rank": ("rank", "stable"),
            "energy_rank_0.95": ("energy_rank", "0.95"),
            "condition_number": ("condition_number",),
        }
        data = heatmap_data(occurrences, metric_paths[metric], filters)
        if data is None:
            return empty_figure(f"Heatmap metric {metric} is unavailable")
        figure = go.Figure(
            go.Heatmap(z=data["matrix"], x=data["units"], y=data["layers"], colorbar_title=metric)
        )
        figure.update_xaxes(title="Unit")
        figure.update_yaxes(title="Layer")
    elif view == "norms":
        data = norm_series(occurrences, filters)
        if not data:
            return empty_figure("Norm summaries are unavailable")
        figure = go.Figure()
        for name, values in data.items():
            if _visible(name, visible_series):
                figure.add_trace(
                    go.Bar(
                        x=[item[0] for item in values],
                        y=[item[1] for item in values],
                        name=f"{name} norms",
                    )
                )
        figure.update_yaxes(title="Mean norm")
    elif view == "inter_layer":
        data = inter_layer_data(occurrences)
        if data is None:
            return empty_figure("Inter-layer analysis is unavailable")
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
    else:
        data = approximation_data(occurrences)
        if data is None:
            return empty_figure("Approximation analysis is unavailable")
        figure = make_subplots(
            rows=1, cols=3, subplot_titles=("Low rank", "Quantization", "Combined Pareto")
        )
        low_rank = data.get("low_rank", {})
        for name in ("frobenius_error", "spectral_error"):
            if name in low_rank and _visible(name, visible_series):
                figure.add_trace(
                    go.Scatter(
                        x=low_rank.get("ranks", []),
                        y=low_rank[name],
                        mode="lines+markers",
                        name=name,
                    ),
                    row=1,
                    col=1,
                )
        quantization = data.get("quantization", {})
        for name in ("frobenius_error", "sqnr_db"):
            if name in quantization and _visible(name, visible_series):
                figure.add_trace(
                    go.Scatter(
                        x=quantization.get("bits", []),
                        y=quantization[name],
                        mode="lines+markers",
                        name=f"quant {name}",
                    ),
                    row=1,
                    col=2,
                )
        records = data.get("records", [])
        pareto = records[0].get("combined", {}).get("pareto", []) if records else []
        if pareto:
            figure.add_trace(
                go.Scatter(
                    x=[point["bits_per_value"] for point in pareto],
                    y=[point["frobenius_error"] for point in pareto],
                    mode="lines+markers",
                    name="Pareto",
                ),
                row=1,
                col=3,
            )
    figure.update_layout(
        template="plotly_white",
        title=f"{target}: {view.replace('_', ' ')}",
        transition_duration=0,
        uirevision=f"{target}:{view}",
    )
    return figure
