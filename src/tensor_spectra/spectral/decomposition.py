"""Float64 leading singular triplets, through the smaller Gram matrix for large matrices."""

from __future__ import annotations

from collections.abc import Callable

import torch

Decomposition = tuple[torch.Tensor, torch.Tensor, torch.Tensor]

# Below this smaller side an exact SVD is already cheap (and small results stay bit-identical).
GRAM_MIN_SIDE = 128
# The Gram path derives one side's vectors as ``A^T u / sigma``; it falls back to an exact SVD
# when a requested singular value is this small relative to the largest one.
GRAM_MIN_RELATIVE_SINGULAR_VALUE = 1e-6


def as_float64(matrix: torch.Tensor) -> torch.Tensor:
    """A detached float64 CPU view or copy of ``matrix``."""
    return matrix.detach().to(device="cpu").to(dtype=torch.float64)


def canonical_signs(decomposition: Decomposition) -> Decomposition:
    """Fix the sign of each singular pair so the largest-magnitude entry of ``u_i`` is positive.

    Singular vectors are only defined up to a joint sign flip of ``(u_i, v_i)``, and LAPACK
    builds pick different signs. Reconstructions are sign-invariant, but quantizing the
    factors (combined low-rank + quantization) is not, so the convention makes those errors
    reproducible across platforms.
    """
    left, singular_values, right_h = decomposition
    if left.shape[1] == 0:
        return decomposition
    pivots = left.abs().argmax(dim=0, keepdim=True)
    signs = torch.where(torch.gather(left, 0, pivots) < 0, -1.0, 1.0).to(left.dtype)
    return left * signs, singular_values, right_h * signs.reshape(-1, 1)


def _gram_decomposition(value: torch.Tensor, rank: int) -> Decomposition | None:
    """Leading triplets from the eigendecomposition of the smaller Gram matrix.

    For ``A`` of shape ``[R, C]`` with ``R <= C``, ``A A^T = U diag(s^2) U^T``: the
    eigenvalues give every singular value (accurate to about ``eps * s_1^2 / s_i`` in absolute
    terms, far below float32 SVD error for the values the analyses use) and
    ``v_i = A^T u_i / s_i`` the other side. Returns ``None`` when that division is unsafe.
    """
    tall = value.shape[0] > value.shape[1]
    gram = value.transpose(0, 1) @ value if tall else value @ value.transpose(0, 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    singular_values = eigenvalues.flip(0).clamp_min(0).sqrt()
    if rank == 0:
        empty = value.new_empty((value.shape[0], 0)), value.new_empty((0, value.shape[1]))
        return empty[0], singular_values, empty[1]
    leading = singular_values[0]
    if leading <= 0 or singular_values[rank - 1] < GRAM_MIN_RELATIVE_SINGULAR_VALUE * leading:
        return None
    vectors = eigenvectors[:, -rank:].flip(1)
    scale = singular_values[:rank]
    if tall:
        return (value @ vectors) / scale, singular_values, vectors.transpose(0, 1)
    return vectors, singular_values, ((value.transpose(0, 1) @ vectors) / scale).transpose(0, 1)


def leading_svd64(matrix: torch.Tensor, rank: int) -> Decomposition:
    """``(U[:, :rank], s, Vh[:rank])`` of ``matrix`` in float64, with canonical signs.

    ``s`` holds all ``min(R, C)`` singular values in decreasing order. Matrices whose smaller
    side reaches ``GRAM_MIN_SIDE`` go through the smaller Gram matrix (1.5x to 15x faster than
    an SVD); others, and ill-conditioned leading ranks, use an exact SVD.
    """
    value = as_float64(matrix)
    rank = max(0, min(int(rank), min(value.shape)))
    if min(value.shape) >= GRAM_MIN_SIDE:
        decomposition = _gram_decomposition(value, rank)
        if decomposition is not None:
            return canonical_signs(decomposition)
    left, singular_values, right_h = torch.linalg.svd(value, full_matrices=False)
    # Copy the leading vectors so cached entries do not keep the full factors alive.
    leading = (left[:, :rank].contiguous(), singular_values, right_h[:rank].contiguous())
    return canonical_signs(leading)


class DecompositionCache:
    """Leading decompositions keyed by matrix identity, shared by the stages of one target.

    Cross-layer analysis and approximation decompose the same per-layer matrices; with a
    shared cache each is decomposed once, at the largest rank either stage needs
    (``rank_for(shape)``). Entries keep their matrix alive; :meth:`discard` drops them.
    """

    def __init__(self, rank_for: Callable[[tuple[int, int]], int] | None = None) -> None:
        self._rank_for = rank_for
        self._entries: dict[int, tuple[torch.Tensor, Decomposition]] = {}

    def get(self, matrix: torch.Tensor, rank: int = 0) -> Decomposition:
        """A decomposition of ``matrix`` with at least ``rank`` leading vectors."""
        shape = (int(matrix.shape[0]), int(matrix.shape[1]))
        needed = min(rank, min(shape))
        entry = self._entries.get(id(matrix))
        if entry is not None and entry[0] is matrix and entry[1][0].shape[1] >= needed:
            return entry[1]
        planned = self._rank_for(shape) if self._rank_for is not None else 0
        decomposition = leading_svd64(matrix, max(rank, planned))
        self._entries[id(matrix)] = (matrix, decomposition)
        return decomposition

    def discard(self, matrix: torch.Tensor) -> None:
        entry = self._entries.get(id(matrix))
        if entry is not None and entry[0] is matrix:
            del self._entries[id(matrix)]
