"""Dash application and callbacks for the interactive result explorer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import plotly.graph_objects as go
from dash import Dash, Input, Output, State, callback_context, dcc, html, no_update

from tensor_spectra.logging import ResultValidationError
from tensor_spectra.viz import load_results
from tensor_spectra.web.data import (
    METRICS,
    build_figure,
    control_options,
    decode_uploaded_result,
    empty_figure,
    run_from_store,
    run_to_store,
    target_selector_style,
)

_CONTROL_STYLE = {"minWidth": "170px", "flex": "1"}


def _options(values: list[Any]) -> list[dict[str, Any]]:
    return [{"label": str(value).replace("_", " "), "value": value} for value in values]


def _initial_result(path: str | Path | None) -> tuple[dict[str, Any] | None, str]:
    if path is None:
        return None, "Load a result path or upload a result.json file."
    runs = load_results([path])
    return run_to_store(runs[0]), f"Loaded {runs[0].path}"


def create_app(initial_path: str | Path | None = None) -> Dash:
    """Create a configured Dash app without starting a server."""
    initial_store, initial_status = _initial_result(initial_path)
    app = Dash(__name__, title="TensorSpectra Explorer", suppress_callback_exceptions=True)
    app.layout = html.Div(
        [
            dcc.Store(id="result-store", data=initial_store, storage_type="memory"),
            html.H1("TensorSpectra Explorer"),
            html.Div(
                [
                    dcc.Input(
                        id="path-input",
                        type="text",
                        value=str(initial_path or ""),
                        placeholder="/path/to/result.json",
                        style={"flex": "1"},
                    ),
                    html.Button("Load path", id="load-button", n_clicks=0),
                    dcc.Upload(
                        id="upload-result",
                        children=html.Button("Upload result.json"),
                        multiple=False,
                    ),
                ],
                style={"display": "flex", "gap": "8px"},
            ),
            html.Div(initial_status, id="load-status", role="status"),
            html.Div(
                [
                    html.Div(
                        [html.Label("Target"), dcc.Dropdown(id="target-selector")],
                        id="target-control",
                        style=_CONTROL_STYLE,
                    ),
                    html.Div(
                        [html.Label("View"), dcc.Dropdown(id="view-selector")],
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
                        options=_options(
                            [
                                "row",
                                "column",
                                "frobenius_error",
                                "spectral_error",
                                "sqnr_db",
                            ]
                        ),
                        value=[
                            "row",
                            "column",
                            "frobenius_error",
                            "spectral_error",
                            "sqnr_db",
                        ],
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
                        options=_options(["png", "svg"]),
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
        State("path-input", "value"),
        State("upload-result", "filename"),
        prevent_initial_call=True,
    )
    def load_result(
        load_clicks: int,
        upload_contents: str | None,
        path_value: str | None,
        upload_filename: str | None,
    ) -> tuple[dict[str, Any] | Any, str]:
        try:
            trigger = callback_context.triggered_id
            if trigger == "upload-result" and upload_contents:
                run = decode_uploaded_result(upload_contents, upload_filename)
            elif load_clicks and path_value:
                runs = load_results([path_value])
                run = runs[0]
            else:
                return no_update, "Choose a result file or path."
            return run_to_store(run), f"Loaded {run.path} ({run.model})"
        except (ResultValidationError, OSError, ValueError) as exc:
            return no_update, f"Error: {exc}"

    @app.callback(
        Output("target-selector", "options"),
        Output("target-selector", "value"),
        Output("target-control", "style"),
        Input("result-store", "data"),
    )
    def populate_targets(
        data: dict[str, Any] | None,
    ) -> tuple[list[dict[str, Any]], Any, dict[str, str]]:
        if not data:
            return [], None, target_selector_style(True)
        controls = control_options(run_from_store(data))
        return (
            _options(controls["targets"]),
            controls["target"],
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
        Input("result-store", "data"),
        Input("target-selector", "value"),
    )
    def populate_controls(data: dict[str, Any] | None, target: str | None) -> tuple[Any, ...]:
        if not data:
            return [], None, [], [], [], [], [], []
        controls = control_options(run_from_store(data), target)
        views = controls["views"]
        return (
            _options(views),
            views[0] if views else None,
            _options(controls["sequence_lengths"]),
            controls["sequence_lengths"],
            _options(controls["layers"]),
            controls["layers"],
            _options(controls["units"]),
            controls["units"],
        )

    @app.callback(
        Output("explorer-graph", "figure"),
        Input("result-store", "data"),
        Input("target-selector", "value"),
        Input("view-selector", "value"),
        Input("metric-selector", "value"),
        Input("length-selector", "value"),
        Input("layer-selector", "value"),
        Input("unit-selector", "value"),
        Input("series-selector", "value"),
    )
    def update_graph(
        data: dict[str, Any] | None,
        target: str | None,
        view: str | None,
        metric: str,
        lengths: list[int] | None,
        layers: list[int] | None,
        units: list[int] | None,
        visible_series: list[str] | None,
    ) -> go.Figure:
        if not data or not target or not view:
            return empty_figure("Load a result and choose a view")
        return build_figure(
            run_from_store(data),
            target,
            view,
            metric=metric,
            sequence_lengths=lengths,
            layers=layers,
            units=units,
            visible_series=visible_series,
        )

    app.clientside_callback(
        """
        function(nClicks, format) {
            if (!nClicks) { return window.dash_clientside.no_update; }
            const graph = document.querySelector('#explorer-graph .js-plotly-plot');
            if (!graph) { return 'Plot is not ready'; }
            Plotly.downloadImage(graph, {
                format: format || 'png',
                filename: 'tensor_spectra-plot',
                width: 1400,
                height: 800,
                scale: 1
            });
            return 'Export requested as ' + format.toUpperCase();
        }
        """,
        Output("export-status", "children"),
        Input("export-button", "n_clicks"),
        State("export-format", "value"),
    )
    return app


def run_server(
    input_path: str | Path | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8050,
    debug: bool = False,
) -> None:
    """Create and run the local explorer server."""
    app = create_app(input_path)
    app.run(host=host, port=port, debug=debug)
