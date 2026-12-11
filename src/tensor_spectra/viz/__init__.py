"""Model-free result selection and deterministic static visualization.

Exports are resolved lazily so that importing light helpers (e.g. ``FIGURE_NAMES``)
does not pull in matplotlib.
"""

from __future__ import annotations

import os
from importlib import import_module
from typing import TYPE_CHECKING, Any

# Matplotlib reads its config dir at import time; set a writable default before any
# viz submodule (figures, style) imports it. This does not import matplotlib itself.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/tensor_spectra-matplotlib")

if TYPE_CHECKING:
    from tensor_spectra.viz.data import (
        ResultRun,
        TargetOccurrence,
        ViewFilters,
        discover_result_paths,
        load_results,
        select_targets,
    )
    from tensor_spectra.viz.figures import render_figures
    from tensor_spectra.viz.names import FIGURE_NAMES
    from tensor_spectra.viz.report import ReportOutcome, render_report, write_index

_EXPORTS = {
    "FIGURE_NAMES": "tensor_spectra.viz.names",
    "ResultRun": "tensor_spectra.viz.data",
    "TargetOccurrence": "tensor_spectra.viz.data",
    "ViewFilters": "tensor_spectra.viz.data",
    "discover_result_paths": "tensor_spectra.viz.data",
    "load_results": "tensor_spectra.viz.data",
    "render_figures": "tensor_spectra.viz.figures",
    "ReportOutcome": "tensor_spectra.viz.report",
    "render_report": "tensor_spectra.viz.report",
    "write_index": "tensor_spectra.viz.report",
    "select_targets": "tensor_spectra.viz.data",
}

__all__ = [
    "FIGURE_NAMES",
    "ReportOutcome",
    "ResultRun",
    "TargetOccurrence",
    "ViewFilters",
    "discover_result_paths",
    "load_results",
    "render_figures",
    "render_report",
    "select_targets",
    "write_index",
]


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value
