"""Model-free extraction of plottable series from result documents.

Shared by the static figures (``viz.figures``) and the web explorer (``web``).
``results`` loads/selects runs and target occurrences; ``common`` holds condition grouping
and summary helpers; the remaining modules mirror the figure families (``spectra``,
``ranks``, ``heatmap``, ``norms``, ``inter_layer``, ``approximation``).
"""

from tensor_spectra.viz.data.approximation import approximation_data
from tensor_spectra.viz.data.common import condition_label, representative_occurrences
from tensor_spectra.viz.data.heatmap import heatmap_data
from tensor_spectra.viz.data.inter_layer import cluster_agreement_series, inter_layer_data
from tensor_spectra.viz.data.norms import norm_depth_profiles, norm_series
from tensor_spectra.viz.data.ranks import (
    RANK_METRIC_PATHS,
    rank_depth_profiles,
    rank_depth_series,
    rank_length_profiles,
    rank_length_series,
)
from tensor_spectra.viz.data.results import (
    ResultRun,
    TargetOccurrence,
    ViewFilters,
    VisualizationWarning,
    discover_result_paths,
    iter_units,
    load_results,
    select_targets,
    target_axes,
)
from tensor_spectra.viz.data.spectra import (
    singular_value_depth_profiles,
    spectral_envelopes,
    spectrum_series,
)

__all__ = [
    "RANK_METRIC_PATHS",
    "ResultRun",
    "TargetOccurrence",
    "ViewFilters",
    "VisualizationWarning",
    "approximation_data",
    "cluster_agreement_series",
    "condition_label",
    "discover_result_paths",
    "heatmap_data",
    "inter_layer_data",
    "iter_units",
    "load_results",
    "norm_depth_profiles",
    "norm_series",
    "rank_depth_profiles",
    "rank_depth_series",
    "rank_length_profiles",
    "rank_length_series",
    "representative_occurrences",
    "select_targets",
    "singular_value_depth_profiles",
    "spectral_envelopes",
    "spectrum_series",
    "target_axes",
]
