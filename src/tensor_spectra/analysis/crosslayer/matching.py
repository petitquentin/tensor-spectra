"""Deterministic maximum-weight assignment for per-unit (head) matching."""

from __future__ import annotations

import numpy as np

from tensor_spectra.analysis.crosslayer.common import CrossLayerError


def hungarian_pairs(similarity: np.ndarray) -> list[tuple[int, int]]:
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
