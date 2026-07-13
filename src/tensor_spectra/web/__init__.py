"""Interactive Plotly Dash explorer for TensorSpectra results."""

from tensor_spectra.web.app import create_app, run_server
from tensor_spectra.web.data import (
    VIEW_NAMES,
    build_figure,
    control_options,
    decode_uploaded_result,
    empty_figure,
    run_from_store,
    run_to_store,
)

__all__ = [
    "VIEW_NAMES",
    "build_figure",
    "control_options",
    "create_app",
    "decode_uploaded_result",
    "empty_figure",
    "run_from_store",
    "run_server",
    "run_to_store",
]
