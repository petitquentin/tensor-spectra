"""Dash application and callbacks for the interactive result explorer."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from dash import Dash, Input, Output, State, callback_context, dcc, html, no_update

from tensor_spectra.logging import ResultValidationError
from tensor_spectra.viz import load_results
from tensor_spectra.web.data import (
    EXPORT_SIZE,
    METRICS,
    SERIES_NAMES,
    ExportError,
    ResultLibrary,
    build_figure,
    control_options,
    decode_uploaded_result,
    empty_figure,
    figure_to_pdf,
    target_selector_style,
    unique_run_labels,
)

_CONTROL_STYLE = {"minWidth": "170px", "flex": "1"}
InitialInput = str | Path | Sequence[str | Path] | None


def _options(values: list[Any]) -> list[dict[str, Any]]:
    return [{"label": str(value).replace("_", " "), "value": value} for value in values]


def _paths(value: InitialInput) -> list[str | Path]:
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        value = [value]
    paths: list[str | Path] = []
    for item in value:
        if isinstance(item, str):
            # The path box accepts several paths separated by commas or new lines.
            paths.extend(
                part.strip() for part in item.replace("\n", ",").split(",") if part.strip()
            )
        else:
            paths.append(item)
    return paths


def _loaded_status(runs: list[Any], total: int) -> str:
    if len(runs) == 1:
        message = f"Loaded {runs[0].path} ({runs[0].model})"
    else:
        message = f"Loaded {len(runs)} results"
    return message if total <= 1 else f"{message}; {total} results available to overlay"


def create_app(initial_path: InitialInput = None) -> Dash:
    """Create a configured Dash app without starting a server."""
    library = ResultLibrary()
    initial_paths = _paths(initial_path)
    initial_runs = load_results(initial_paths) if initial_paths else []
    initial_keys = [library.add(run) for run in initial_runs]
    initial_status = (
        _loaded_status(initial_runs, len(initial_runs))
        if initial_runs
        else "Load result paths or upload result.json files."
    )
    app = Dash(__name__, title="TensorSpectra Explorer", suppress_callback_exceptions=True)
    app.layout = html.Div(
        [
            dcc.Store(id="result-store", data=initial_keys, storage_type="memory"),
            dcc.Download(id="export-download"),
            html.H1("TensorSpectra Explorer"),
            html.Div(
                [
                    dcc.Input(
                        id="path-input",
                        type="text",
                        value=", ".join(str(path) for path in initial_paths),
                        placeholder="/path/to/result.json, /path/to/runs/ (comma-separated)",
                        style={"flex": "1"},
                    ),
                    html.Button("Add path", id="load-button", n_clicks=0),
                    dcc.Upload(
                        id="upload-result",
                        children=html.Button("Upload result.json"),
                        multiple=True,
                    ),
                    html.Button("Clear", id="clear-button", n_clicks=0),
                ],
                style={"display": "flex", "gap": "8px"},
            ),
            html.Div(initial_status, id="load-status", role="status"),
            html.Div(
                [
                    html.Div(
                        [html.Label("Runs"), dcc.Dropdown(id="run-selector", multi=True)],
                        id="run-control",
                        style=_CONTROL_STYLE,
                    ),
                    html.Div(
                        [html.Label("Targets"), dcc.Dropdown(id="target-selector", multi=True)],
                        id="target-control",
                        style=_CONTROL_STYLE,
                    ),
                    html.Div(
                        [html.Label("View"), dcc.Dropdown(id="view-selector", clearable=False)],
                        style=_CONTROL_STYLE,
                    ),
                    html.Div(
                        [
                            html.Label("Metric"),
                            dcc.Dropdown(
                                id="metric-selector",
                                options=_options(list(METRICS)),
                                value="effective_rank",
                                clearable=False,
                            ),
                        ],
                        style=_CONTROL_STYLE,
                    ),
                    html.Div(
                        [
                            html.Label("Sequence lengths"),
                            dcc.Dropdown(id="length-selector", multi=True),
                        ],
                        style=_CONTROL_STYLE,
                    ),
                    html.Div(
                        [html.Label("Layers"), dcc.Dropdown(id="layer-selector", multi=True)],
                        style=_CONTROL_STYLE,
                    ),
                    html.Div(
                        [html.Label("Units"), dcc.Dropdown(id="unit-selector", multi=True)],
                        style=_CONTROL_STYLE,
                    ),
                ],
                style={"display": "flex", "gap": "10px", "flexWrap": "wrap", "marginTop": "12px"},
            ),
            html.Div(
                [
                    html.Label("Visible series"),
                    dcc.Checklist(
                        id="series-selector",
                        options=_options(list(SERIES_NAMES)),
                        value=list(SERIES_NAMES),
                        inline=True,
                    ),
                ],
                style={"marginTop": "10px"},
            ),
            dcc.Graph(
                id="explorer-graph",
                figure=empty_figure("Load a result to begin"),
                config={"displaylogo": False, "responsive": True},
                style={"height": "650px"},
            ),
            html.Div(
                [
                    dcc.Dropdown(
                        id="export-format",
                        options=_options(["png", "svg", "pdf"]),
                        value="png",
                        clearable=False,
                        style={"width": "110px"},
                    ),
                    html.Button("Download current plot", id="export-button", n_clicks=0),
                    html.Span(id="export-status"),
                ],
                style={"display": "flex", "gap": "8px", "alignItems": "center"},
            ),
        ],
        style={
            "fontFamily": "sans-serif",
            "maxWidth": "1500px",
            "margin": "auto",
            "padding": "16px",
        },
    )

    @app.callback(
        Output("result-store", "data"),
        Output("load-status", "children"),
        Input("load-button", "n_clicks"),
        Input("upload-result", "contents"),
        Input("clear-button", "n_clicks"),
        State("path-input", "value"),
        State("upload-result", "filename"),
        State("result-store", "data"),
        prevent_initial_call=True,
    )
    def load_result(
        load_clicks: int,
        upload_contents: list[str] | str | None,
        clear_clicks: int,
        path_value: str | None,
        upload_filenames: list[str] | str | None,
        keys: list[str] | None,
    ) -> tuple[list[str] | Any, str]:
        trigger = callback_context.triggered_id
        if trigger == "clear-button":
            library.clear()
            return [], "Cleared all results."
        try:
            if trigger == "upload-result" and upload_contents:
                contents = (
                    upload_contents if isinstance(upload_contents, list) else [upload_contents]
                )
                names = upload_filenames if isinstance(upload_filenames, list) else []
                runs = [
                    decode_uploaded_result(content, names[index] if index < len(names) else None)
                    for index, content in enumerate(contents)
                ]
            elif trigger == "load-button" and _paths(path_value):
                runs = load_results(_paths(path_value))
            else:
                return no_update, "Choose a result file or path."
        except (ResultValidationError, OSError, ValueError) as exc:
            return no_update, f"Error: {exc}"
        loaded = list(keys or [])
        for run in runs:
            key = library.add(run)
            if key not in loaded:
                loaded.append(key)
        return loaded, _loaded_status(runs, len(loaded))

    @app.callback(
        Output("run-selector", "options"),
        Output("run-selector", "value"),
        Output("run-control", "style"),
        Input("result-store", "data"),
    )
    def populate_runs(keys: list[str] | None) -> tuple[list[dict[str, Any]], list[str], Any]:
        runs = library.get(keys)
        present = [key for key in keys or [] if library.get([key])]
        options = [
            {"label": label, "value": key}
            for label, key in zip(unique_run_labels(runs), present, strict=True)
        ]
        # A new result is overlaid on the others; the selector appears once there are two.
        return options, present, {**_CONTROL_STYLE, **target_selector_style(len(runs) <= 1)}

    @app.callback(
        Output("target-selector", "options"),
        Output("target-selector", "value"),
        Output("target-control", "style"),
        Input("run-selector", "value"),
        State("target-selector", "value"),
    )
    def populate_targets(
        run_keys: list[str] | None, current: list[str] | None
    ) -> tuple[list[dict[str, Any]], list[str], dict[str, str]]:
        runs = library.get(run_keys)
        if not runs:
            return [], [], target_selector_style(True)
        controls = control_options(runs, current)
        return (
            _options(controls["targets"]),
            controls["selected_targets"],
            {**_CONTROL_STYLE, **target_selector_style(controls["single_target"])},
        )

    @app.callback(
        Output("view-selector", "options"),
        Output("view-selector", "value"),
        Output("length-selector", "options"),
        Output("length-selector", "value"),
        Output("layer-selector", "options"),
        Output("layer-selector", "value"),
        Output("unit-selector", "options"),
        Output("unit-selector", "value"),
        Input("run-selector", "value"),
        Input("target-selector", "value"),
        State("view-selector", "value"),
    )
    def populate_controls(
        run_keys: list[str] | None, targets: list[str] | None, view: str | None
    ) -> tuple[Any, ...]:
        runs = library.get(run_keys)
        if not runs or not targets:
            return [], None, [], [], [], [], [], []
        controls = control_options(runs, targets)
        views = controls["views"]
        return (
            _options(views),
            view if view in views else (views[0] if views else None),
            _options(controls["sequence_lengths"]),
            controls["sequence_lengths"],
            _options(controls["layers"]),
            controls["layers"],
            _options(controls["units"]),
            controls["units"],
        )

    @app.callback(
        Output("explorer-graph", "figure"),
        Input("run-selector", "value"),
        Input("target-selector", "value"),
        Input("view-selector", "value"),
        Input("metric-selector", "value"),
        Input("length-selector", "value"),
        Input("layer-selector", "value"),
        Input("unit-selector", "value"),
        Input("series-selector", "value"),
    )
    def update_graph(
        run_keys: list[str] | None,
        targets: list[str] | None,
        view: str | None,
        metric: str,
        lengths: list[int] | None,
        layers: list[int] | None,
        units: list[int] | None,
        visible_series: list[str] | None,
    ) -> go.Figure:
        runs = library.get(run_keys)
        if not runs or not targets or not view:
            return empty_figure("Load a result and choose a view")
        return build_figure(
            runs,
            targets,
            view,
            metric=metric,
            sequence_lengths=lengths,
            layers=layers,
            units=units,
            visible_series=visible_series,
        )

    app.clientside_callback(
        f"""
        function(nClicks, format) {{
            if (!nClicks) {{ return window.dash_clientside.no_update; }}
            if (format === 'pdf') {{ return 'Rendering PDF on the server...'; }}
            const graph = document.querySelector('#explorer-graph .js-plotly-plot');
            if (!graph) {{ return 'Plot is not ready'; }}
            Plotly.downloadImage(graph, {{
                format: format || 'png',
                filename: 'tensor_spectra-plot',
                width: {EXPORT_SIZE[0]},
                height: {EXPORT_SIZE[1]},
                scale: 1
            }});
            return 'Export requested as ' + format.toUpperCase();
        }}
        """,
        Output("export-status", "children"),
        Input("export-button", "n_clicks"),
        State("export-format", "value"),
    )

    @app.callback(
        Output("export-download", "data"),
        Output("export-status", "children", allow_duplicate=True),
        Input("export-button", "n_clicks"),
        State("export-format", "value"),
        State("explorer-graph", "figure"),
        prevent_initial_call=True,
    )
    def export_pdf(
        n_clicks: int, export_format: str, figure: dict[str, Any] | None
    ) -> tuple[Any, Any]:
        # Browsers only export PNG/SVG: PDF is rendered from the same figure on the server.
        if export_format != "pdf" or not n_clicks or not figure:
            return no_update, no_update
        try:
            content = figure_to_pdf(figure)
        except ExportError as exc:
            return no_update, str(exc)
        return dcc.send_bytes(content, "tensor_spectra-plot.pdf"), "Exported PDF"

    return app


def run_server(
    input_path: InitialInput = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8050,
    debug: bool = False,
) -> None:
    """Create and run the local explorer server."""
    app = create_app(input_path)
    app.run(host=host, port=port, debug=debug)
