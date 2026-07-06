"""Pure target-agnostic spectral analysis."""

from tensorspectra.spectral.engine import (
    OUTLIER_IQR_MULTIPLIER,
    SpectralInputError,
    analyze_matrix,
    analyze_spectrum,
)
from tensorspectra.spectral.options import SpectralOptions

__all__ = [
    "OUTLIER_IQR_MULTIPLIER",
    "SpectralInputError",
    "SpectralOptions",
    "analyze_matrix",
    "analyze_spectrum",
]
