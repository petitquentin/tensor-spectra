"""Subspace comparisons used by target-level analysis orchestration."""

from __future__ import annotations

import torch


def principal_angles(
    left_basis: torch.Tensor,
    right_basis: torch.Tensor,
    *,
    top_k: int | None = None,
) -> torch.Tensor:
    """Return principal angles in radians between two column-space bases."""
    if left_basis.ndim != 2 or right_basis.ndim != 2:
        raise ValueError("principal-angle bases must be two-dimensional")
    if left_basis.shape[0] != right_basis.shape[0]:
        raise ValueError("principal-angle bases must share their row dimension")
    available = min(left_basis.shape[1], right_basis.shape[1])
    k = available if top_k is None else min(top_k, available)
    if k <= 0:
        return torch.empty(0, dtype=torch.float32, device=left_basis.device)
    left = left_basis[:, :k].to(dtype=torch.float32)
    right = right_basis[:, :k].to(dtype=torch.float32, device=left.device)
    cosines = torch.linalg.svdvals(left.transpose(0, 1) @ right).clamp(0, 1)
    return torch.acos(cosines)
