"""Pure target-agnostic spectral analysis."""

from tensor_spectra.spectral.engine import (
    OUTLIER_IQR_MULTIPLIER,
    SpectralInputError,
    analyze_matrices,
    analyze_matrix,
    analyze_spectrum,
    analyze_truncated,
)
from tensor_spectra.spectral.options import SpectralOptions
from tensor_spectra.spectral.randomized import (
    RandomizedSVD,
    randomized_singular_values,
    randomized_svd,
)

__all__ = [
    "OUTLIER_IQR_MULTIPLIER",
    "RandomizedSVD",
    "SpectralInputError",
    "SpectralOptions",
    "analyze_matrices",
    "analyze_matrix",
    "analyze_spectrum",
    "analyze_truncated",
    "randomized_singular_values",
    "randomized_svd",
]
