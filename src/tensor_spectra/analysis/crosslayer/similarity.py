"""Layer-by-layer similarity/distance matrices over a target bundle."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from itertools import combinations
from typing import Any

import numpy as np
import torch

from tensor_spectra.analysis.crosslayer.common import CrossLayerError, MeasureName, PairComparison
from tensor_spectra.analysis.crosslayer.features import MatrixFeatures
from tensor_spectra.analysis.crosslayer.matching import hungarian_pairs
from tensor_spectra.analysis.crosslayer.measures import compare_matrices
from tensor_spectra.extraction import MatrixRecord, TargetBundle
from tensor_spectra.spectral.decomposition import DecompositionCache


def _records_by_layer(bundle: TargetBundle) -> dict[int, list[MatrixRecord]]:
    grouped: dict[int, list[MatrixRecord]] = defaultdict(list)
    for record in bundle.records:
        grouped[record.layer].append(record)
    return {
        layer: sorted(records, key=lambda item: -1 if item.unit is None else item.unit)
        for layer, records in sorted(grouped.items())
    }


def _layer_parts(
    records: Sequence[MatrixRecord], *, static: bool, target: str
) -> tuple[list[torch.Tensor], int]:
    """The unit matrices of one layer and the axis they are concatenated along."""
    matrices = [record.matrix for record in records]
    if len(matrices) == 1:
        return matrices, 0
    if not static:
        if len({matrix.shape[0] for matrix in matrices}) != 1:
            raise CrossLayerError("activation units do not share their token dimension")
        return matrices, 1
    if target == "weights.o_proj":
        return matrices, 1
    if target in {"weights.q_proj", "weights.k_proj", "weights.v_proj"}:
        return matrices, 0
    if len({matrix.shape[1] for matrix in matrices}) == 1:
        return matrices, 0
    if len({matrix.shape[0] for matrix in matrices}) == 1:
        return matrices, 1
    raise CrossLayerError("static units cannot be combined on a shared input or output axis")


FeatureCache = dict[tuple[int, int | None], MatrixFeatures]


def _unit_comparison(
    left: Sequence[MatrixRecord],
    right: Sequence[MatrixRecord],
    measure: MeasureName,
    *,
    static: bool,
    top_k: int,
    matching: str,
    cache: FeatureCache,
    decompositions: DecompositionCache | None,
) -> PairComparison:
    def features(record: MatrixRecord) -> MatrixFeatures:
        key = (record.layer, record.unit)
        if key not in cache:
            cache[key] = MatrixFeatures(record.matrix, decompositions)
        return cache[key]

    comparisons = [
        [
            compare_matrices(
                features(left_record),
                features(right_record),
                measure,
                static=static,
                top_k=top_k,
            )
            for right_record in right
        ]
        for left_record in left
    ]
    similarities = np.asarray(
        [[comparison.similarity for comparison in row] for row in comparisons]
    )
    if matching == "identity":
        pairs = [(index, index) for index in range(min(len(left), len(right)))]
    else:
        pairs = hungarian_pairs(similarities)
    selected = [comparisons[row][column] for row, column in pairs]
    return PairComparison(
        similarity=float(np.mean([item.similarity for item in selected])),
        distance=float(np.mean([item.distance for item in selected])),
        details={
            "matching": matching,
            "pairs": [
                {
                    "left_unit": left[row].unit,
                    "right_unit": right[column].unit,
                    "similarity": comparisons[row][column].similarity,
                }
                for row, column in pairs
            ],
        },
    )


def _layer_features(
    bundle: TargetBundle,
    grouped: dict[int, list[MatrixRecord]],
    cache: FeatureCache,
    decompositions: DecompositionCache | None,
) -> dict[int, MatrixFeatures]:
    # Unit -1 marks a whole-layer representation (concatenated units) in the shared cache.
    for layer, records in grouped.items():
        if (layer, -1) not in cache:
            parts, dim = _layer_parts(records, static=bundle.static, target=bundle.target)
            cache[(layer, -1)] = MatrixFeatures.concatenated(parts, dim, decompositions)
    return {layer: cache[(layer, -1)] for layer in grouped}


def similarity_matrix(
    bundle: TargetBundle,
    measure: MeasureName,
    *,
    granularity: str = "per_layer",
    top_k: int = 16,
    per_unit_matching: str = "hungarian",
    cache: FeatureCache | None = None,
    decompositions: DecompositionCache | None = None,
) -> dict[str, Any]:
    """Build one symmetric layer-by-layer similarity and distance matrix.

    ``cache`` may be shared across calls on the same bundle (e.g. several measures) so
    per-layer decompositions are computed once instead of once per layer pair;
    ``decompositions`` shares single-matrix decompositions with other stages.
    """
    features_cache: FeatureCache = {} if cache is None else cache
    grouped = _records_by_layer(bundle)
    layers = list(grouped)
    size = len(layers)
    similarity = np.eye(size, dtype=np.float64)
    distance = np.zeros((size, size), dtype=np.float64)
    pair_details: list[dict[str, Any]] = []
    representations = (
        _layer_features(bundle, grouped, features_cache, decompositions)
        if granularity == "per_layer"
        else None
    )
    for first, second in combinations(range(size), 2):
        if representations is not None:
            comparison = compare_matrices(
                representations[layers[first]],
                representations[layers[second]],
                measure,
                static=bundle.static,
                top_k=top_k,
            )
        else:
            comparison = _unit_comparison(
                grouped[layers[first]],
                grouped[layers[second]],
                measure,
                static=bundle.static,
                top_k=top_k,
                matching=per_unit_matching,
                cache=features_cache,
                decompositions=decompositions,
            )
        similarity[first, second] = similarity[second, first] = comparison.similarity
        distance[first, second] = distance[second, first] = comparison.distance
        if comparison.details:
            pair_details.append(
                {
                    "layer_a": layers[first],
                    "layer_b": layers[second],
                    **comparison.details,
                }
            )
    return {
        "measure": measure,
        "layers": layers,
        "matrix": similarity.tolist(),
        "distance_matrix": distance.tolist(),
        "adjacent_curve": [float(similarity[index, index + 1]) for index in range(size - 1)],
        "pair_details": pair_details,
    }
