"""Pure target-agnostic spectral analysis."""

from tensor_spectra.spectral.engine import (
    OUTLIER_IQR_MULTIPLIER,
    SpectralInputError,
    analyze_matrices,
    analyze_matrix,
    analyze_spectrum,
)
from tensor_spectra.spectral.options import SpectralOptions
from tensor_spectra.spectral.randomized import randomized_singular_values

__all__ = [
    "OUTLIER_IQR_MULTIPLIER",
    "SpectralInputError",
    "SpectralOptions",
    "analyze_matrices",
    "analyze_matrix",
    "analyze_spectrum",
    "randomized_singular_values",
]
