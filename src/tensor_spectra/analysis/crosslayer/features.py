"""Per-matrix quantities (bases, spectra, Gram norms) computed once and reused across pairs."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch

from tensor_spectra.analysis.crosslayer.common import CrossLayerError
from tensor_spectra.spectral.decomposition import DecompositionCache, leading_svd64

# Centered float64 copies are cached per layer only up to this size, so long sequences
# (e.g. 65k tokens x 4k channels = 2 GiB per layer) fall back to recomputing per pair.
CENTERED_CACHE_MAX_BYTES = 64 * 2**20


def _as_matrix(value: torch.Tensor) -> torch.Tensor:
    if not isinstance(value, torch.Tensor) or value.ndim != 2 or min(value.shape) <= 0:
        raise CrossLayerError("cross-layer inputs must be non-empty matrices")
    return value.detach().to(device="cpu").to(dtype=torch.float64)


class MatrixFeatures:
    """Per-matrix quantities computed once and shared by every pairwise comparison.

    Only small derived values are retained (singular values, top-k bases, scalar norms,
    a token Gram matrix when it is no larger than the matrix itself, and the centered
    float64 matrix up to ``CENTERED_CACHE_MAX_BYTES``), so caching one instance per layer
    keeps memory proportional to the input bundle.
    """

    __slots__ = (
        "_basis_k",
        "_centered",
        "_decompositions",
        "_dim",
        "_gram",
        "_left",
        "_matrix",
        "_parts",
        "_right",
        "_self_norm",
        "_shape",
        "_spectrum",
    )

    def __init__(
        self, matrix: torch.Tensor, decompositions: DecompositionCache | None = None
    ) -> None:
        """``decompositions`` shares this matrix's decomposition with other stages."""
        if not isinstance(matrix, torch.Tensor) or matrix.ndim != 2 or min(matrix.shape) <= 0:
            raise CrossLayerError("cross-layer inputs must be non-empty matrices")
        self._matrix: torch.Tensor | None = matrix
        self._decompositions = decompositions
        self._parts: tuple[torch.Tensor, ...] = (matrix,)
        self._dim = 0
        self._shape = (int(matrix.shape[0]), int(matrix.shape[1]))
        self._reset()

    @classmethod
    def concatenated(
        cls,
        parts: Sequence[torch.Tensor],
        dim: int,
        decompositions: DecompositionCache | None = None,
    ) -> MatrixFeatures:
        """Features of ``torch.cat(parts, dim)`` that never keep the concatenation alive.

        A whole-layer representation (all heads side by side) is as large as the layer's
        records; caching one per layer duplicated the bundle (28 GB for Llama-3.2-1B
        attention probabilities at 3.7k tokens). Only references to the parts are kept and
        the float64 matrix is assembled when a derived quantity needs it.
        """
        if len(parts) == 1:
            return cls(parts[0], decompositions)
        for part in parts:
            if not isinstance(part, torch.Tensor) or part.ndim != 2 or min(part.shape) <= 0:
                raise CrossLayerError("cross-layer inputs must be non-empty matrices")
        other = 1 - dim
        if len({int(part.shape[other]) for part in parts}) != 1:
            raise CrossLayerError("concatenated parts do not share their other dimension")
        features = cls.__new__(cls)
        features._matrix = None
        features._decompositions = None
        features._parts = tuple(parts)
        features._dim = dim
        size = sum(int(part.shape[dim]) for part in parts)
        shared = int(parts[0].shape[other])
        features._shape = (size, shared) if dim == 0 else (shared, size)
        features._reset()
        return features

    def _reset(self) -> None:
        self._basis_k = 0
        self._left: torch.Tensor | None = None
        self._right: torch.Tensor | None = None
        self._spectrum: torch.Tensor | None = None
        self._gram: torch.Tensor | None = None
        self._self_norm: torch.Tensor | None = None
        self._centered: torch.Tensor | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return self._shape

    @property
    def matrix(self) -> torch.Tensor:
        """The matrix itself (assembled on demand when it is a concatenation)."""
        if self._matrix is not None:
            return self._matrix
        return torch.cat(self._parts, dim=self._dim)

    def as_float64(self) -> torch.Tensor:
        """A float64 CPU copy, written part by part without a float32 concatenation."""
        if self._matrix is not None:
            return _as_matrix(self._matrix)
        result = torch.empty(self._shape, dtype=torch.float64)
        offset = 0
        for part in self._parts:
            size = int(part.shape[self._dim])
            result.narrow(self._dim, offset, size).copy_(part.detach().to(device="cpu"))
            offset += size
        return result

    def centered(self) -> torch.Tensor:
        if self._centered is not None:
            return self._centered
        value = self.as_float64()
        if value is self._matrix:  # already float64 on the CPU: never center in place
            value = value.clone()
        centered = value.sub_(value.mean(dim=0, keepdim=True))
        if centered.numel() * centered.element_size() <= CENTERED_CACHE_MAX_BYTES:
            self._centered = centered
        return centered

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
        if self._matrix is not None and self._decompositions is not None:
            left, singular_values, right_h = self._decompositions.get(self._matrix, k)
        else:
            left, singular_values, right_h = leading_svd64(self.as_float64(), k)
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
            self._decompose(0)
        assert self._spectrum is not None
        return self._spectrum


def as_features(value: torch.Tensor | MatrixFeatures) -> MatrixFeatures:
    return value if isinstance(value, MatrixFeatures) else MatrixFeatures(value)
