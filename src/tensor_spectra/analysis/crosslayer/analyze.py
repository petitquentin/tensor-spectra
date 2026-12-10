"""Config-driven cross-layer analysis of a bundle and cross-target cluster agreement."""

from __future__ import annotations

from itertools import combinations
from typing import Any

from tensor_spectra.analysis.crosslayer.clustering import adjusted_rand_index, cluster_similarity
from tensor_spectra.analysis.crosslayer.common import CrossLayerError, MeasureName
from tensor_spectra.analysis.crosslayer.similarity import FeatureCache, similarity_matrix
from tensor_spectra.config import TensorSpectraConfig
from tensor_spectra.extraction import TargetBundle
from tensor_spectra.spectral.decomposition import DecompositionCache


def clustering_metric(config: TensorSpectraConfig, *, static: bool) -> MeasureName:
    """The similarity measure layers are clustered on: ``static_metric`` for weight targets."""
    clustering = config.cross_layer.clustering
    return clustering.static_metric if static else clustering.metric


def analyze_cross_layer(
    bundle: TargetBundle,
    config: TensorSpectraConfig,
    decompositions: DecompositionCache | None = None,
) -> dict[str, Any]:
    """Compute configured measures and clustering for one target bundle.

    ``decompositions`` shares per-matrix decompositions with the approximation stage.
    """
    if not config.cross_layer.enabled:
        return {"enabled": False, "reason": "cross_layer.enabled is false"}
    if config.cross_layer.targets is not None and bundle.target not in config.cross_layer.targets:
        return {"enabled": False, "reason": "target is excluded by cross_layer.targets"}
    measures: dict[str, Any] = {}
    cache: FeatureCache = {}
    for measure in config.cross_layer.measures:
        try:
            measures[measure] = similarity_matrix(
                bundle,
                measure,
                granularity=config.cross_layer.granularity,
                top_k=config.cross_layer.top_k_subspace,
                per_unit_matching=config.cross_layer.per_unit_matching,
                cache=cache,
                decompositions=decompositions,
            )
        except CrossLayerError as exc:
            measures[measure] = {"enabled": False, "error": str(exc)}

    clustering_config = config.cross_layer.clustering
    clustering_measure = clustering_metric(config, static=bundle.static)
    clustering_source = measures.get(clustering_measure)
    if not isinstance(clustering_source, dict) or "matrix" not in clustering_source:
        try:
            clustering_source = similarity_matrix(
                bundle,
                clustering_measure,
                granularity=config.cross_layer.granularity,
                top_k=config.cross_layer.top_k_subspace,
                per_unit_matching=config.cross_layer.per_unit_matching,
                cache=cache,
                decompositions=decompositions,
            )
        except CrossLayerError as exc:
            clustering_source = None
            clustering = {"enabled": False, "measure": clustering_measure, "error": str(exc)}
    if clustering_source is not None:
        clustering = {
            "enabled": True,
            "measure": clustering_measure,
            **cluster_similarity(
                clustering_source["matrix"],
                method=clustering_config.method,
                linkage_method=clustering_config.linkage,
                select_k=clustering_config.select_k,
                fixed_k=clustering_config.fixed_k,
                seed=config.seed,
            ),
        }
    primary = next((value for value in measures.values() if "matrix" in value), None)
    result: dict[str, Any] = {
        "enabled": True,
        "granularity": config.cross_layer.granularity,
        "measures": measures,
        "clustering": clustering,
    }
    if primary is not None:
        result.update(
            {
                "measure": primary["measure"],
                "layers": primary["layers"],
                "matrix": primary["matrix"],
                "adjacent_curve": primary["adjacent_curve"],
            }
        )
    return result


def cross_target_agreement(targets: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Compare cluster labels for targets defined on the same layer index set."""
    eligible = {
        target: result["inter_layer_similarity"]
        for target, result in targets.items()
        if isinstance(result.get("inter_layer_similarity"), dict)
        and result["inter_layer_similarity"].get("clustering", {}).get("labels")
    }
    agreement: dict[str, Any] = {}
    for first, second in combinations(sorted(eligible), 2):
        first_result = eligible[first]
        second_result = eligible[second]
        first_layers = first_result.get("layers")
        second_layers = second_result.get("layers")
        if first_layers != second_layers:
            continue
        agreement[f"{first}|{second}"] = {
            "adjusted_rand_index": adjusted_rand_index(
                first_result["clustering"]["labels"],
                second_result["clustering"]["labels"],
            ),
            "layers": first_layers,
        }
    return {"cluster_label_agreement": agreement}
