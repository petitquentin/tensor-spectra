"""Target-independent analysis orchestration."""

from tensorspectra.analysis.crosslayer import (
    CrossLayerError,
    adjusted_rand_index,
    analyze_cross_layer,
    cluster_similarity,
    compare_matrices,
    cross_target_agreement,
    linear_cka,
    silhouette_score,
    similarity_matrix,
)
from tensorspectra.analysis.orchestrator import AnalysisError, estimate_result_bytes, run
from tensorspectra.analysis.subspaces import principal_angles

__all__ = [
    "AnalysisError",
    "CrossLayerError",
    "adjusted_rand_index",
    "analyze_cross_layer",
    "cluster_similarity",
    "compare_matrices",
    "cross_target_agreement",
    "estimate_result_bytes",
    "linear_cka",
    "principal_angles",
    "run",
    "silhouette_score",
    "similarity_matrix",
]
