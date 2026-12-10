"""Target-independent analysis orchestration."""

from tensor_spectra.analysis.compose import CompositionError, compose_bundle
from tensor_spectra.analysis.crosslayer import (
    CrossLayerError,
    adjusted_rand_index,
    analyze_cross_layer,
    cluster_similarity,
    clustering_metric,
    compare_matrices,
    cross_target_agreement,
    linear_cka,
    silhouette_score,
    similarity_matrix,
)
from tensor_spectra.analysis.orchestrator import (
    AnalysisError,
    analyze_target,
    attach_attention_aware,
    calibration_for,
    estimate_result_bytes,
    run,
)
from tensor_spectra.analysis.subspaces import principal_angles

__all__ = [
    "AnalysisError",
    "CompositionError",
    "CrossLayerError",
    "adjusted_rand_index",
    "analyze_cross_layer",
    "analyze_target",
    "attach_attention_aware",
    "calibration_for",
    "cluster_similarity",
    "clustering_metric",
    "compare_matrices",
    "compose_bundle",
    "cross_target_agreement",
    "estimate_result_bytes",
    "linear_cka",
    "principal_angles",
    "run",
    "silhouette_score",
    "similarity_matrix",
]
