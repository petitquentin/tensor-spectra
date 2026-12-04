"""Per-matrix quantities (bases, spectra, Gram norms) computed once and reused across pairs."""

from __future__ import annotations

from typing import Literal

import torch

from tensor_spectra.analysis.crosslayer.common import CrossLayerError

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
        "_gram",
        "_left",
        "_right",
        "_self_norm",
        "_spectrum",
        "matrix",
    )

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
        self._centered: torch.Tensor | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return (self.matrix.shape[0], self.matrix.shape[1])

    def as_float64(self) -> torch.Tensor:
        return _as_matrix(self.matrix)

    def centered(self) -> torch.Tensor:
        if self._centered is not None:
            return self._centered
        value = self.as_float64()
        centered = value - value.mean(dim=0, keepdim=True)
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


def as_features(value: torch.Tensor | MatrixFeatures) -> MatrixFeatures:
    return value if isinstance(value, MatrixFeatures) else MatrixFeatures(value)
