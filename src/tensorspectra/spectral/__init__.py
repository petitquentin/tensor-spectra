"""Pure target-agnostic spectral analysis."""

from tensorspectra.spectral.engine import (
    OUTLIER_IQR_MULTIPLIER,
    SpectralInputError,
    analyze_matrix,
    analyze_spectrum,
)
from tensorspectra.spectral.options import SpectralOptions
from tensorspectra.spectral.randomized import randomized_singular_values

__all__ = [
    "OUTLIER_IQR_MULTIPLIER",
    "SpectralInputError",
    "SpectralOptions",
    "analyze_matrix",
    "analyze_spectrum",
    "randomized_singular_values",
]
