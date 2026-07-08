"""Target-agnostic reconstruction approximation analysis."""

from tensorspectra.approx.combined import combined_pareto
from tensorspectra.approx.functional import (
    analyze_attention_aware,
    causal_attention,
    compare_rope_spectra,
)
from tensorspectra.approx.low_rank import (
    low_rank_curve,
    resolve_ranks,
    truncated_svd,
)
from tensorspectra.approx.orchestrator import analyze_bundle_approximation
from tensorspectra.approx.quant import quantization_curve, quantize_dequantize

__all__ = [
    "analyze_attention_aware",
    "analyze_bundle_approximation",
    "causal_attention",
    "combined_pareto",
    "compare_rope_spectra",
    "low_rank_curve",
    "quantization_curve",
    "quantize_dequantize",
    "resolve_ranks",
    "truncated_svd",
]
