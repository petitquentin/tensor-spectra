"""Pairwise layer-representation measures: CKA, principal angles, spectra, Procrustes, raw."""

from __future__ import annotations

import math
from typing import Literal

import torch

from tensor_spectra.analysis.crosslayer.common import CrossLayerError, MeasureName, PairComparison
from tensor_spectra.analysis.crosslayer.features import MatrixFeatures, as_features


def _cka(x: MatrixFeatures, y: MatrixFeatures) -> float:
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
    return _cka(MatrixFeatures(left), MatrixFeatures(right))


def _subspace_comparison(
    x: MatrixFeatures,
    y: MatrixFeatures,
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


def _normalized_spectrum(features: MatrixFeatures) -> torch.Tensor:
    values = features.spectrum()
    total = values.sum()
    if total <= 0:
        return torch.full_like(values, 1 / len(values))
    return values / total


def _spectral_comparison(x: MatrixFeatures, y: MatrixFeatures) -> PairComparison:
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


def _procrustes_comparison(left: MatrixFeatures, right: MatrixFeatures) -> PairComparison:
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


def _raw_comparison(left: MatrixFeatures, right: MatrixFeatures) -> PairComparison:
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
    left: torch.Tensor | MatrixFeatures,
    right: torch.Tensor | MatrixFeatures,
    measure: MeasureName,
    *,
    static: bool = False,
    top_k: int = 16,
) -> PairComparison:
    """Compare two layer representations with target-class-aware dispatch."""
    x = as_features(left)
    y = as_features(right)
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
