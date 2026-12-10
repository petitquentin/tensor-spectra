"""Cross-depth matrix similarity, grouping, and target-agreement analysis.

Layout: ``common`` (types/errors) -> ``features`` (cached per-matrix SVD/Gram/spectrum)
-> ``measures`` (CKA, principal angles, spectral divergence, Procrustes, raw) ->
``similarity`` (layer x layer matrices, per-unit matching via ``matching``) ->
``clustering`` (linkage, silhouette, spectral, ARI) -> ``analyze`` (config-driven entry
points used by the orchestrator).
"""

from tensor_spectra.analysis.crosslayer.analyze import (
    analyze_cross_layer,
    clustering_metric,
    cross_target_agreement,
)
from tensor_spectra.analysis.crosslayer.clustering import (
    adjusted_rand_index,
    cluster_similarity,
    silhouette_score,
)
from tensor_spectra.analysis.crosslayer.common import CrossLayerError, MeasureName, PairComparison
from tensor_spectra.analysis.crosslayer.measures import compare_matrices, linear_cka
from tensor_spectra.analysis.crosslayer.similarity import FeatureCache, similarity_matrix

__all__ = [
    "CrossLayerError",
    "FeatureCache",
    "MeasureName",
    "PairComparison",
    "adjusted_rand_index",
    "analyze_cross_layer",
    "cluster_similarity",
    "clustering_metric",
    "compare_matrices",
    "cross_target_agreement",
    "linear_cka",
    "silhouette_score",
    "similarity_matrix",
]
