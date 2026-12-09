"""Interactive Plotly Dash explorer for TensorSpectra results."""

from tensor_spectra.web.app import create_app, run_server
from tensor_spectra.web.data import (
    VIEW_NAMES,
    ExportError,
    PresetError,
    ResultLibrary,
    Series,
    apply_view_preset,
    build_figure,
    control_options,
    decode_uploaded_result,
    empty_figure,
    figure_to_pdf,
    overlay_series,
    read_view_preset,
    run_from_store,
    run_to_store,
    view_preset,
)

__all__ = [
    "VIEW_NAMES",
    "ExportError",
    "PresetError",
    "ResultLibrary",
    "Series",
    "apply_view_preset",
    "build_figure",
    "control_options",
    "create_app",
    "decode_uploaded_result",
    "empty_figure",
    "figure_to_pdf",
    "overlay_series",
    "read_view_preset",
    "run_from_store",
    "run_server",
    "run_to_store",
    "view_preset",
]
