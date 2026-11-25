"""Cross-depth matrix similarity, grouping, and target-agreement analysis."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from typing import Any, Literal

import numpy as np
import torch

from tensor_spectra.config import TensorSpectraConfig
from tensor_spectra.extraction import MatrixRecord, TargetBundle

MeasureName = Literal["cka", "principal_angles", "spectral_divergence", "procrustes", "raw"]


class CrossLayerError(ValueError):
    """Raised when a cross-layer measure is undefined for the supplied target."""


@dataclass(frozen=True, slots=True)
class PairComparison:
    similarity: float
    distance: float
    details: dict[str, Any]


def _as_matrix(value: torch.Tensor) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.ndim != 2 or min(value.shape) <= 0:
        raise CrossLayerError("cross-layer inputs must be non-empty matrices")
    return value.detach().to(dtype=torch.float64, device="cpu")


class _MatrixFeatures:
    """Per-matrix quantities computed once and shared by every pairwise comparison.

    Only small derived values are retained (singular values, top-k bases, scalar norms,
    and a token Gram matrix when it is no larger than the matrix itself), so caching one
    instance per layer keeps memory proportional to the input bundle.
    """

    __slots__ = ("_basis_k", "_gram", "_left", "_right", "_self_norm", "_spectrum", "matrix")

    def __init__(self, matrix: torch.Tensor) -> None:
        if not isinstance(matrix, torch.Tensor) or matrix.ndim != 2 or min(matrix.shape) <= 0:
            raise CrossLayerError("cross-layer inputs must be non-empty matrices")
        self.matrix = matrix
        self._basis_k = 0
        self._left: torch.Tensor | None = None
        self._right: torch.Tensor | None = None
        self._spectrum: torch.Tensor | None = None
        self._gram: torch.Tensor | None = None
        self._self_norm: torch.Tensor | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return (self.matrix.shape[0], self.matrix.shape[1])

    def as_float64(self) -> torch.Tensor:
        return _as_matrix(self.matrix)

    def centered(self) -> torch.Tensor:
        value = self.as_float64()
        return value - value.mean(dim=0, keepdim=True)

    @property
    def uses_token_gram(self) -> bool:
        rows, columns = self.shape
        return rows <= columns

    def token_gram(self) -> torch.Tensor:
        if self._gram is None:
            centered = self.centered()
            self._gram = centered @ centered.transpose(0, 1)
        return self._gram

    def cka_self_norm(self) -> torch.Tensor:
        """Frobenius norm of the centered Gram matrix (identical in token or feature space)."""
        if self._self_norm is None:
            if self.uses_token_gram:
                self._self_norm = torch.linalg.matrix_norm(self.token_gram())
            else:
                centered = self.centered()
                self._self_norm = torch.linalg.matrix_norm(centered.transpose(0, 1) @ centered)
        return self._self_norm

    def _decompose(self, k: int) -> None:
        left, singular_values, right_h = torch.linalg.svd(self.as_float64(), full_matrices=False)
        self._spectrum = singular_values
        self._basis_k = k
        self._left = left[:, :k].contiguous()
        self._right = right_h[:k].transpose(0, 1).contiguous()

    def basis(self, side: Literal["left", "right"], k: int) -> torch.Tensor:
        """Top-``k`` left (column-space) or right (row-space) singular vectors."""
        if self._left is None or self._basis_k < k:
            self._decompose(k)
        basis = self._left if side == "left" else self._right
        assert basis is not None
        return basis[:, :k]

    def spectrum(self) -> torch.Tensor:
        if self._spectrum is None:
            self._spectrum = torch.linalg.svdvals(self.as_float64())
        return self._spectrum


def _features(value: torch.Tensor | _MatrixFeatures) -> _MatrixFeatures:
    return value if isinstance(value, _MatrixFeatures) else _MatrixFeatures(value)


def _cka(x: _MatrixFeatures, y: _MatrixFeatures) -> float:
    if x.shape[0] != y.shape[0]:
        raise CrossLayerError("linear CKA inputs must share their row/sample dimension")
    if x.uses_token_gram and y.uses_token_gram:
        # <Kx, Ky>_F = ||Yc^T Xc||_F^2 with token Grams K = Xc Xc^T (cheaper when R <= C).
        cross = (x.token_gram() * y.token_gram()).sum()
    else:
        cross = torch.linalg.matrix_norm(y.centered().transpose(0, 1) @ x.centered()).square()
    x_norm = x.cka_self_norm()
    y_norm = y.cka_self_norm()
    denominator = x_norm * y_norm
    if denominator == 0:
        return 1.0 if x_norm == 0 and y_norm == 0 else 0.0
    return float((cross / denominator).clamp(0, 1).item())


def linear_cka(left: torch.Tensor, right: torch.Tensor) -> float:
    """Column-centered linear CKA on matrices sharing a sample/token axis."""
    return _cka(_MatrixFeatures(left), _MatrixFeatures(right))


def _subspace_comparison(
    x: _MatrixFeatures,
    y: _MatrixFeatures,
    *,
    top_k: int,
    static: bool,
) -> PairComparison:
    side: Literal["left", "right"]
    if static:
        if x.shape[1] == y.shape[1]:
            side, label = "right", "input"
        elif x.shape[0] == y.shape[0]:
            side, label = "left", "output"
        else:
            raise CrossLayerError(
                "static principal angles require a shared input or output dimension"
            )
    else:
        if x.shape[0] != y.shape[0]:
            raise CrossLayerError("activation principal angles require a shared token axis")
        side, label = "left", "tokens"
    k = min(top_k, min(x.shape), min(y.shape))
    if k <= 0:
        raise CrossLayerError("principal-angle comparison has no available subspace dimensions")
    cosines = torch.linalg.svdvals(x.basis(side, k).transpose(0, 1) @ y.basis(side, k)).clamp(0, 1)
    angles = torch.acos(cosines)
    chordal = torch.sqrt(torch.sin(angles).square().sum())
    normalized_distance = float((chordal / math.sqrt(k)).clamp(0, 1).item())
    return PairComparison(
        similarity=1.0 - normalized_distance,
        distance=normalized_distance,
        details={
            "angles": angles.to(dtype=torch.float32).tolist(),
            "mean_angle": float(angles.mean().item()),
            "chordal_distance": float(chordal.item()),
            "normalized_chordal_distance": normalized_distance,
            "top_k": k,
            "subspace_side": label,
        },
    )


def _normalized_spectrum(features: _MatrixFeatures) -> torch.Tensor:
    values = features.spectrum()
    total = values.sum()
    if total <= 0:
        return torch.full_like(values, 1 / len(values))
    return values / total


def _spectral_comparison(x: _MatrixFeatures, y: _MatrixFeatures) -> PairComparison:
    first = _normalized_spectrum(x)
    second = _normalized_spectrum(y)
    size = max(len(first), len(second))
    first = torch.nn.functional.pad(first, (0, size - len(first)))
    second = torch.nn.functional.pad(second, (0, size - len(second)))
    cosine_denominator = torch.linalg.vector_norm(first) * torch.linalg.vector_norm(second)
    cosine = (
        float((torch.dot(first, second) / cosine_denominator).clamp(0, 1).item())
        if cosine_denominator > 0
        else 1.0
    )
    midpoint = 0.5 * (first + second)

    def kl_divergence(values: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        mask = values > 0
        return (values[mask] * (values[mask] / reference[mask]).log()).sum()

    js = 0.5 * (kl_divergence(first, midpoint) + kl_divergence(second, midpoint))
    normalized_js = float((js / math.log(2)).clamp(0, 1).item())
    return PairComparison(
        similarity=1.0 - normalized_js,
        distance=normalized_js,
        details={
            "cosine_similarity": cosine,
            "jensen_shannon_divergence": float(js.item()),
            "normalized_jensen_shannon": normalized_js,
        },
    )


def _procrustes_comparison(left: _MatrixFeatures, right: _MatrixFeatures) -> PairComparison:
    if left.shape != right.shape:
        raise CrossLayerError("Procrustes comparison requires shape-matched matrices")
    x = left.as_float64()
    y = right.as_float64()
    norm = torch.linalg.matrix_norm(x)
    if norm == 0:
        distance = 0.0 if torch.linalg.matrix_norm(y) == 0 else math.inf
    else:
        u, _, vh = torch.linalg.svd(x.transpose(0, 1) @ y, full_matrices=False)
        rotation = u @ vh
        distance = float((torch.linalg.matrix_norm(x @ rotation - y) / norm).item())
    similarity = 0.0 if not math.isfinite(distance) else 1.0 / (1.0 + distance)
    return PairComparison(similarity, distance, {"aligned_relative_frobenius": distance})


def _raw_comparison(left: _MatrixFeatures, right: _MatrixFeatures) -> PairComparison:
    if left.shape != right.shape:
        raise CrossLayerError("raw Frobenius comparison requires shape-matched matrices")
    x = left.as_float64()
    y = right.as_float64()
    norm = torch.linalg.matrix_norm(x)
    if norm == 0:
        distance = 0.0 if torch.linalg.matrix_norm(y) == 0 else math.inf
    else:
        distance = float((torch.linalg.matrix_norm(x - y) / norm).item())
    similarity = 0.0 if not math.isfinite(distance) else 1.0 / (1.0 + distance)
    return PairComparison(similarity, distance, {"relative_frobenius": distance})


def compare_matrices(
    left: torch.Tensor | _MatrixFeatures,
    right: torch.Tensor | _MatrixFeatures,
    measure: MeasureName,
    *,
    static: bool = False,
    top_k: int = 16,
) -> PairComparison:
    """Compare two layer representations with target-class-aware dispatch."""
    x = _features(left)
    y = _features(right)
    if measure == "cka":
        if static:
            raise CrossLayerError("token-anchored CKA is undefined for static weight targets")
        similarity = _cka(x, y)
        return PairComparison(similarity, 1.0 - similarity, {})
    if measure == "principal_angles":
        return _subspace_comparison(x, y, top_k=top_k, static=static)
    if measure == "spectral_divergence":
        return _spectral_comparison(x, y)
    if measure == "procrustes":
        return _procrustes_comparison(x, y)
    if measure == "raw":
        return _raw_comparison(x, y)
    raise CrossLayerError(f"unknown cross-layer measure: {measure}")


def _records_by_layer(bundle: TargetBundle) -> dict[int, list[MatrixRecord]]:
    grouped: dict[int, list[MatrixRecord]] = defaultdict(list)
    for record in bundle.records:
        grouped[record.layer].append(record)
    return {
        layer: sorted(records, key=lambda item: -1 if item.unit is None else item.unit)
        for layer, records in sorted(grouped.items())
    }


def _layer_matrix(records: Sequence[MatrixRecord], *, static: bool, target: str) -> torch.Tensor:
    matrices = [record.matrix for record in records]
    if len(matrices) == 1:
        return matrices[0]
    if not static:
        if len({matrix.shape[0] for matrix in matrices}) != 1:
            raise CrossLayerError("activation units do not share their token dimension")
        return torch.cat(matrices, dim=1)
    if target == "weights.o_proj":
        return torch.cat(matrices, dim=1)
    if target in {"weights.q_proj", "weights.k_proj", "weights.v_proj"}:
        return torch.cat(matrices, dim=0)
    if len({matrix.shape[1] for matrix in matrices}) == 1:
        return torch.cat(matrices, dim=0)
    if len({matrix.shape[0] for matrix in matrices}) == 1:
        return torch.cat(matrices, dim=1)
    raise CrossLayerError("static units cannot be combined on a shared input or output axis")


def _hungarian_pairs(similarity: np.ndarray) -> list[tuple[int, int]]:
    """Maximum-weight rectangular assignment with deterministic tie handling."""
    if similarity.ndim != 2 or min(similarity.shape) <= 0:
        raise CrossLayerError("Hungarian matching requires a non-empty similarity matrix")
    transposed = similarity.shape[0] > similarity.shape[1]
    weights = similarity.T if transposed else similarity
    rows, columns = weights.shape
    cost = weights.max() - weights
    u = np.zeros(rows + 1)
    v = np.zeros(columns + 1)
    matching = np.zeros(columns + 1, dtype=int)
    path = np.zeros(columns + 1, dtype=int)
    for row in range(1, rows + 1):
        matching[0] = row
        column = 0
        minimum = np.full(columns + 1, np.inf)
        used = np.zeros(columns + 1, dtype=bool)
        while True:
            used[column] = True
            active_row = matching[column]
            free = ~used[1:]
            reduced = cost[active_row - 1] - u[active_row] - v[1:]
            improved = free & (reduced < minimum[1:])
            minimum[1:][improved] = reduced[improved]
            path[1:][improved] = column
            candidates = np.where(free, minimum[1:], np.inf)
            next_column = int(np.argmin(candidates)) + 1
            delta = candidates[next_column - 1]
            if not np.isfinite(delta):
                raise CrossLayerError("Hungarian matching requires finite similarities")
            u[matching[used]] += delta
            v[used] -= delta
            minimum[~used] -= delta
            column = next_column
            if matching[column] == 0:
                break
        while True:
            previous = path[column]
            matching[column] = matching[previous]
            column = previous
            if column == 0:
                break
    pairs = [
        (matching[column] - 1, column - 1) for column in range(1, columns + 1) if matching[column]
    ]
    if transposed:
        pairs = [(column, row) for row, column in pairs]
    return sorted(pairs)


FeatureCache = dict[tuple[int, int | None], _MatrixFeatures]


def _unit_comparison(
    left: Sequence[MatrixRecord],
    right: Sequence[MatrixRecord],
    measure: MeasureName,
    *,
    static: bool,
    top_k: int,
    matching: str,
    cache: FeatureCache,
) -> PairComparison:
    def features(record: MatrixRecord) -> _MatrixFeatures:
        key = (record.layer, record.unit)
        if key not in cache:
            cache[key] = _MatrixFeatures(record.matrix)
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
        pairs = _hungarian_pairs(similarities)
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
) -> dict[int, _MatrixFeatures]:
    # Unit -1 marks a whole-layer representation (concatenated units) in the shared cache.
    for layer, records in grouped.items():
        if (layer, -1) not in cache:
            cache[(layer, -1)] = _MatrixFeatures(
                _layer_matrix(records, static=bundle.static, target=bundle.target)
            )
    return {layer: cache[(layer, -1)] for layer in grouped}


def similarity_matrix(
    bundle: TargetBundle,
    measure: MeasureName,
    *,
    granularity: str = "layer",
    top_k: int = 16,
    per_unit_matching: str = "hungarian",
    cache: FeatureCache | None = None,
) -> dict[str, Any]:
    """Build one symmetric layer-by-layer similarity and distance matrix.

    ``cache`` may be shared across calls on the same bundle (e.g. several measures) so
    per-layer decompositions are computed once instead of once per layer pair.
    """
    features_cache: FeatureCache = {} if cache is None else cache
    grouped = _records_by_layer(bundle)
    layers = list(grouped)
    size = len(layers)
    similarity = np.eye(size, dtype=np.float64)
    distance = np.zeros((size, size), dtype=np.float64)
    pair_details: list[dict[str, Any]] = []
    representations = (
        _layer_features(bundle, grouped, features_cache) if granularity == "layer" else None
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


def _agglomerative_linkage(distance: np.ndarray, method: str) -> list[list[float | int]]:
    count = len(distance)
    active = list(range(count))
    sizes = {index: 1 for index in active}
    distances = {
        (first, second): float(distance[first, second])
        for first in range(count)
        for second in range(first + 1, count)
    }
    linkage: list[list[float | int]] = []
    next_id = count
    while len(active) > 1:
        first, second = min(
            combinations(active, 2),
            key=lambda pair: (distances[tuple(sorted(pair))], pair),
        )
        merged_distance = distances[tuple(sorted((first, second)))]
        merged_size = sizes[first] + sizes[second]
        linkage.append([first, second, merged_distance, merged_size])
        for other in active:
            if other in {first, second}:
                continue
            first_distance = distances[tuple(sorted((first, other)))]
            second_distance = distances[tuple(sorted((second, other)))]
            if method == "single":
                updated = min(first_distance, second_distance)
            elif method == "complete":
                updated = max(first_distance, second_distance)
            elif method == "ward":
                other_size = sizes[other]
                total = merged_size + other_size
                squared = (
                    (other_size + sizes[first]) / total * first_distance**2
                    + (other_size + sizes[second]) / total * second_distance**2
                    - other_size / total * merged_distance**2
                )
                updated = math.sqrt(max(0.0, squared))
            else:
                updated = (
                    sizes[first] * first_distance + sizes[second] * second_distance
                ) / merged_size
            distances[tuple(sorted((next_id, other)))] = updated
        active = [item for item in active if item not in {first, second}]
        active.append(next_id)
        sizes[next_id] = merged_size
        next_id += 1
    return linkage


def _labels_from_linkage(
    sample_count: int, linkage: Sequence[Sequence[float | int]], cluster_count: int
) -> list[int]:
    clusters: dict[int, set[int]] = {index: {index} for index in range(sample_count)}
    for step, row in enumerate(linkage[: sample_count - cluster_count]):
        left, right = int(row[0]), int(row[1])
        clusters[sample_count + step] = clusters.pop(left) | clusters.pop(right)
    ordered = sorted(clusters.values(), key=lambda members: min(members))
    labels = [0] * sample_count
    for label, members in enumerate(ordered):
        for member in members:
            labels[member] = label
    return labels


def silhouette_score(distance: np.ndarray, labels: Sequence[int]) -> float:
    """Mean silhouette over a precomputed symmetric distance matrix."""
    values = np.asarray(distance, dtype=np.float64)
    label_array = np.asarray(labels)
    unique = np.unique(label_array)
    if len(unique) <= 1 or len(unique) >= len(values):
        return 0.0
    scores: list[float] = []
    for index, label in enumerate(label_array):
        same = np.flatnonzero(label_array == label)
        same = same[same != index]
        if len(same) == 0:
            scores.append(0.0)
            continue
        within = float(values[index, same].mean())
        nearest = min(
            float(values[index, label_array == other].mean()) for other in unique if other != label
        )
        denominator = max(within, nearest)
        scores.append((nearest - within) / denominator if denominator > 0 else 0.0)
    return float(np.mean(scores))


def _spectral_labels(similarity: np.ndarray, cluster_count: int, seed: int) -> list[int]:
    affinity = np.asarray(similarity, dtype=np.float64).copy()
    affinity = np.clip(affinity, 0, None)
    degrees = affinity.sum(axis=1)
    inverse = np.where(degrees > 0, degrees**-0.5, 0.0)
    normalized = inverse[:, None] * affinity * inverse[None, :]
    _, vectors = np.linalg.eigh(normalized)
    embedding = vectors[:, -cluster_count:]
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    embedding = np.divide(embedding, norms, out=np.zeros_like(embedding), where=norms > 0)
    rng = np.random.default_rng(seed)
    centroids = [int(rng.integers(len(embedding)))]
    while len(centroids) < cluster_count:
        nearest = np.min(
            np.stack([np.square(embedding - embedding[index]).sum(axis=1) for index in centroids]),
            axis=0,
        )
        centroids.append(int(np.argmax(nearest)))
    centers = embedding[centroids]
    labels = np.zeros(len(embedding), dtype=int)
    for _ in range(100):
        new_labels = np.argmin(
            np.square(embedding[:, None, :] - centers[None, :, :]).sum(axis=2), axis=1
        )
        if np.array_equal(new_labels, labels) and _ > 0:
            break
        labels = new_labels
        for cluster in range(cluster_count):
            members = embedding[labels == cluster]
            if len(members):
                centers[cluster] = members.mean(axis=0)
    return _normalize_labels(labels.tolist())


def _normalize_labels(labels: Sequence[int]) -> list[int]:
    mapping: dict[int, int] = {}
    normalized = []
    for label in labels:
        mapping.setdefault(int(label), len(mapping))
        normalized.append(mapping[int(label)])
    return normalized


def cluster_similarity(
    similarity: Sequence[Sequence[float]],
    *,
    method: str = "agglomerative",
    linkage_method: str = "average",
    select_k: str = "silhouette",
    fixed_k: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Cluster a similarity matrix with deterministic count selection."""
    matrix = np.asarray(similarity, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or len(matrix) == 0:
        raise CrossLayerError("clustering requires a non-empty square similarity matrix")
    if not np.allclose(matrix, matrix.T) or not np.allclose(np.diag(matrix), 1):
        raise CrossLayerError("clustering similarity must be symmetric with a unit diagonal")
    count = len(matrix)
    distance = np.clip(1.0 - matrix, 0.0, None)
    linkage = _agglomerative_linkage(distance, linkage_method)
    if method == "none":
        return {
            "method": "none",
            "n_clusters": None,
            "labels": [],
            "linkage": [],
            "silhouette": None,
        }
    if count == 1 or np.allclose(distance, 0):
        return {
            "method": method,
            "n_clusters": 1,
            "labels": [0] * count,
            "linkage": linkage,
            "silhouette": 0.0,
        }
    if select_k == "fixed":
        if fixed_k is None or fixed_k > count:
            raise CrossLayerError(f"fixed cluster count must be between 2 and {count}")
        candidates = [fixed_k]
    elif select_k == "none":
        candidates = [1]
    else:
        candidates = list(range(2, count)) or [2]

    def labels_for(cluster_count: int) -> list[int]:
        if cluster_count == 1:
            return [0] * count
        if method == "spectral":
            return _spectral_labels(matrix, cluster_count, seed)
        return _labels_from_linkage(count, linkage, cluster_count)

    evaluated = [
        (silhouette_score(distance, labels := labels_for(candidate)), candidate, labels)
        for candidate in candidates
    ]
    score, cluster_count, labels = max(evaluated, key=lambda item: (item[0], -item[1]))
    return {
        "method": method,
        "n_clusters": cluster_count,
        "labels": _normalize_labels(labels),
        "linkage": linkage if method == "agglomerative" else [],
        "silhouette": score,
    }


def analyze_cross_layer(bundle: TargetBundle, config: TensorSpectraConfig) -> dict[str, Any]:
    """Compute configured measures and clustering for one target bundle."""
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
            )
        except CrossLayerError as exc:
            measures[measure] = {"enabled": False, "error": str(exc)}

    clustering_config = config.cross_layer.clustering
    clustering_measure = clustering_config.metric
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


def adjusted_rand_index(first: Sequence[int], second: Sequence[int]) -> float:
    """Adjusted Rand index with exact handling for degenerate equal partitions."""
    if len(first) != len(second) or not first:
        raise CrossLayerError("ARI label vectors must have the same non-zero length")
    first_values = np.asarray(first)
    second_values = np.asarray(second)
    first_labels = {value: index for index, value in enumerate(np.unique(first_values))}
    second_labels = {value: index for index, value in enumerate(np.unique(second_values))}
    contingency = np.zeros((len(first_labels), len(second_labels)), dtype=np.int64)
    for left, right in zip(first_values, second_values, strict=True):
        contingency[first_labels[left], second_labels[right]] += 1

    def choose_two(values: np.ndarray) -> float:
        return float((values * (values - 1) // 2).sum())

    pair_count = len(first) * (len(first) - 1) / 2
    if pair_count == 0:
        return 1.0
    observed = choose_two(contingency)
    first_pairs = choose_two(contingency.sum(axis=1))
    second_pairs = choose_two(contingency.sum(axis=0))
    expected = first_pairs * second_pairs / pair_count
    maximum = 0.5 * (first_pairs + second_pairs)
    denominator = maximum - expected
    if denominator == 0:
        return 1.0 if np.array_equal(_normalize_labels(first), _normalize_labels(second)) else 0.0
    return float((observed - expected) / denominator)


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
