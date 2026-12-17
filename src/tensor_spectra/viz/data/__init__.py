"""Model-free extraction of plottable series from result documents.

Shared by the static figures (``viz.figures``) and the web explorer (``web``).
``results`` loads/selects runs and target occurrences; ``common`` holds condition grouping
and summary helpers; the remaining modules mirror the figure families (``spectra``,
``depth``, ``ranks``, ``heatmap``, ``norms``, ``inter_layer``, ``approximation``, ``rope``), and
``tables`` formats depth profiles, layer spectra, occupied levels and RoPE comparisons as
pgfplots data tables.
"""

from tensor_spectra.viz.data.approximation import approximation_data, occupied_levels_profiles
from tensor_spectra.viz.data.common import condition_label, representative_occurrences
from tensor_spectra.viz.data.depth import (
    BANDS,
    DEPTH_AXES,
    depth_axis_label,
    layer_positions,
    layer_spectra_profiles,
    metric_depth_profiles,
    metric_value,
)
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
from tensor_spectra.viz.data.rope import ROPE_TARGETS, rope_comparison_profiles
from tensor_spectra.viz.data.spectra import (
    singular_values_depth_profiles,
    spectral_envelopes,
    spectrum_series,
)
from tensor_spectra.viz.data.tables import (
    format_table,
    layer_spectra_table,
    metric_depth_table,
    occupied_levels_table,
    rope_comparison_table,
)

__all__ = [
    "BANDS",
    "DEPTH_AXES",
    "RANK_METRIC_PATHS",
    "ROPE_TARGETS",
    "ResultRun",
    "TargetOccurrence",
    "ViewFilters",
    "VisualizationWarning",
    "approximation_data",
    "cluster_agreement_series",
    "condition_label",
    "depth_axis_label",
    "discover_result_paths",
    "format_table",
    "heatmap_data",
    "inter_layer_data",
    "iter_units",
    "layer_positions",
    "layer_spectra_profiles",
    "layer_spectra_table",
    "load_results",
    "metric_depth_profiles",
    "metric_depth_table",
    "metric_value",
    "norm_depth_profiles",
    "norm_series",
    "occupied_levels_profiles",
    "occupied_levels_table",
    "rank_depth_profiles",
    "rank_depth_series",
    "rank_length_profiles",
    "rank_length_series",
    "representative_occurrences",
    "rope_comparison_profiles",
    "rope_comparison_table",
    "select_targets",
    "singular_values_depth_profiles",
    "spectral_envelopes",
    "spectrum_series",
    "target_axes",
]
