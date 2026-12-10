"""Target-agnostic reconstruction approximation analysis."""

from tensor_spectra.approx.combined import combined_pareto, shared_operating_points
from tensor_spectra.approx.functional import (
    analyze_attention_aware,
    causal_attention,
    compare_rope_spectra,
)
from tensor_spectra.approx.low_rank import (
    canonical_signs,
    low_rank_curve,
    resolve_ranks,
    truncated_svd,
    whitened_low_rank_curve,
)
from tensor_spectra.approx.orchestrator import analyze_bundle_approximation
from tensor_spectra.approx.quant import quantization_curve, quantize_dequantize

__all__ = [
    "analyze_attention_aware",
    "analyze_bundle_approximation",
    "canonical_signs",
    "causal_attention",
    "combined_pareto",
    "compare_rope_spectra",
    "low_rank_curve",
    "quantization_curve",
    "quantize_dequantize",
    "resolve_ranks",
    "shared_operating_points",
    "truncated_svd",
    "whitened_low_rank_curve",
]
