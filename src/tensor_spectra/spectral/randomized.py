"""Deterministic randomized top-k SVD (values, optional leading vectors, provenance)."""

from __future__ import annotations

from typing import NamedTuple

import torch

from tensor_spectra.results import SVDProvenance
from tensor_spectra.spectral.engine import SpectralInputError


class RandomizedSVD(NamedTuple):
    """Top-k singular values ``[k]``, optional vectors ``[R, k]``/``[k, C]``, provenance."""

    values: torch.Tensor
    left: torch.Tensor | None
    right_h: torch.Tensor | None
    provenance: SVDProvenance


def randomized_svd(
    matrix: torch.Tensor,
    top_k: int,
    *,
    seed: int,
    oversampling: int = 8,
    power_iterations: int = 2,
    compute_vectors: bool = False,
) -> RandomizedSVD:
    """Deterministic approximate top-k SVD (Halko et al. range finder with power iterations).

    When the sketch would span the smaller side of the matrix, the exact thin SVD is used
    instead and the provenance says ``method: "exact"``.
    """
    if not isinstance(matrix, torch.Tensor) or matrix.ndim != 2 or min(matrix.shape) <= 0:
        raise SpectralInputError("randomized SVD requires a non-empty two-dimensional tensor")
    if top_k <= 0:
        raise SpectralInputError("randomized SVD top_k must be positive")
    if oversampling < 0 or power_iterations < 0:
        raise SpectralInputError("randomized SVD oversampling and power_iterations must be >= 0")
    value = matrix.detach().to(dtype=torch.float32)
    rank = min(top_k, min(value.shape))
    sketch_size = min(min(value.shape), rank + oversampling)
    exact = sketch_size == min(value.shape)
    provenance: SVDProvenance = {
        "method": "exact" if exact else "randomized",
        "top_k": rank,
        "oversampling": oversampling,
        "power_iterations": power_iterations,
        "sketch_size": sketch_size,
        "seed": seed,
    }
    if exact:
        source = value
        basis = None
    else:
        generator = torch.Generator(device=value.device)
        generator.manual_seed(seed)
        omega = torch.randn(
            value.shape[1],
            sketch_size,
            dtype=value.dtype,
            device=value.device,
            generator=generator,
        )
        basis = torch.linalg.qr(value @ omega, mode="reduced").Q
        for _ in range(power_iterations):
            basis = torch.linalg.qr(value @ (value.transpose(0, 1) @ basis), mode="reduced").Q
        source = basis.transpose(0, 1) @ value
    if not compute_vectors:
        return RandomizedSVD(torch.linalg.svdvals(source)[:rank], None, None, provenance)
    left, values, right_h = torch.linalg.svd(source, full_matrices=False)
    if basis is not None:
        left = basis @ left
    return RandomizedSVD(values[:rank], left[:, :rank], right_h[:rank], provenance)


def randomized_singular_values(
    matrix: torch.Tensor,
    top_k: int,
    *,
    seed: int,
    oversampling: int = 8,
    power_iterations: int = 2,
) -> torch.Tensor:
    """Return deterministic approximate top-k singular values in descending order."""
    return randomized_svd(
        matrix, top_k, seed=seed, oversampling=oversampling, power_iterations=power_iterations
    ).values
