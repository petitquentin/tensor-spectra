"""Static figure catalogue and deterministic PNG/PGF rendering.

One module per figure family (``spectra``, ``ranks``, ``heatmap``, ``norms``,
``inter_layer``, ``approximation``, ``rope``, ``comparison``); each exposes ``*_figure`` builders
that take selected :class:`~tensor_spectra.viz.data.TargetOccurrence` objects and return a
Matplotlib figure. ``render`` maps names (``tensor_spectra.viz.names.FIGURE_NAMES``) to
builders and writes files. To add a figure: write the data series in ``viz.data``, the
builder here, then register it in ``render._BUILDERS`` and ``viz.names``.
"""

from tensor_spectra.viz.figures.render import build_figure, render_figures
from tensor_spectra.viz.names import FIGURE_NAMES

__all__ = [
    "FIGURE_NAMES",
    "build_figure",
    "render_figures",
]
