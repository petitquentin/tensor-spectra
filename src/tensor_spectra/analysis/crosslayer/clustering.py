"""Clustering of layer similarity matrices and partition agreement scores."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import combinations
from typing import Any

import numpy as np

from tensor_spectra.analysis.crosslayer.common import CrossLayerError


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
