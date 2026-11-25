"""Shared types and errors for cross-layer analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

MeasureName = Literal["cka", "principal_angles", "spectral_divergence", "procrustes", "raw"]


class CrossLayerError(ValueError):
    """Raised when a cross-layer measure is undefined for the supplied target."""


@dataclass(frozen=True, slots=True)
class PairComparison:
    similarity: float
    distance: float
    details: dict[str, Any]
