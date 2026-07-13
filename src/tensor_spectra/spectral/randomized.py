"""Deterministic randomized top-k singular-value estimation."""

from __future__ import annotations

import torch

from tensor_spectra.spectral.engine import SpectralInputError


def randomized_singular_values(
    matrix: torch.Tensor,
    top_k: int,
    *,
    seed: int,
    oversampling: int = 8,
    power_iterations: int = 2,
) -> torch.Tensor:
    """Return deterministic approximate top-k singular values in descending order."""
    if not isinstance(matrix, torch.Tensor) or matrix.ndim != 2 or min(matrix.shape) <= 0:
        raise SpectralInputError("randomized SVD requires a non-empty two-dimensional tensor")
    if top_k <= 0:
        raise SpectralInputError("randomized SVD top_k must be positive")
    value = matrix.detach().to(dtype=torch.float32)
    rank = min(top_k, min(value.shape))
    sketch_size = min(min(value.shape), rank + oversampling)
    if sketch_size == min(value.shape):
        return torch.linalg.svdvals(value)[:rank]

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
    compressed = basis.transpose(0, 1) @ value
    return torch.linalg.svdvals(compressed)[:rank]
