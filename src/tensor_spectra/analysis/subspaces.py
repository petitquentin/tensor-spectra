"""Principal angles between subspaces, computed in float64 and accurate for small angles."""

from __future__ import annotations

import torch


def principal_angles64(left_basis: torch.Tensor, right_basis: torch.Tensor) -> torch.Tensor:
    """Principal angles in radians (ascending, float64, CPU) between two orthonormal bases.

    Both bases have the same number of columns. ``acos`` of the cosines loses accuracy near
    zero (an ulp of the cosine moves a 0.03 rad angle by ~2e-6 in float32), so angles whose
    cosine exceeds ``1/sqrt(2)`` are taken from the sines instead: the singular values of
    ``R - L (L^T R)`` (Knyazev and Argentati, as in ``scipy.linalg.subspace_angles``).
    """
    left = left_basis.detach().to(device="cpu").to(dtype=torch.float64)
    right = right_basis.detach().to(device="cpu").to(dtype=torch.float64)
    product = left.transpose(0, 1) @ right
    cosines = torch.linalg.svdvals(product).clamp(0, 1)
    angles = torch.acos(cosines)
    small = cosines.square() >= 0.5
    if bool(small.any()):
        sines = torch.linalg.svdvals(right - left @ product).clamp(0, 1).flip(0)
        angles = torch.where(small, torch.asin(sines), angles)
    return angles


def principal_angles(
    left_basis: torch.Tensor,
    right_basis: torch.Tensor,
    *,
    top_k: int | None = None,
) -> torch.Tensor:
    """Return float32 principal angles in radians (ascending) between two column-space bases."""
    if left_basis.ndim != 2 or right_basis.ndim != 2:
        raise ValueError("principal-angle bases must be two-dimensional")
    if left_basis.shape[0] != right_basis.shape[0]:
        raise ValueError("principal-angle bases must share their row dimension")
    available = min(left_basis.shape[1], right_basis.shape[1])
    k = available if top_k is None else min(top_k, available)
    if k <= 0:
        return torch.empty(0, dtype=torch.float32)
    return principal_angles64(left_basis[:, :k], right_basis[:, :k]).to(dtype=torch.float32)
