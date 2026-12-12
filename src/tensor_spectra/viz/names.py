"""Static figure catalogue names (dependency-free, safe to import from the CLI)."""

from __future__ import annotations

FIGURE_NAMES = (
    "spectra",
    "singular_values_depth",
    "singular_value_ratio_depth",
    "metric_depth",
    "layer_spectra",
    "rank_depth",
    "rank_length",
    "heatmap",
    "norms",
    "inter_layer",
    "approximation",
    "occupied_levels",
    "rope_comparison",
    "target_comparison",
)

# Figures that can also be written as pgfplots data tables (``format="dat"``).
TABLE_FIGURE_NAMES = ("metric_depth", "layer_spectra", "occupied_levels", "rope_comparison")
