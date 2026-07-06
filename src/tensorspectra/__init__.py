"""TensorSpectra: reproducible spectral analysis for Transformer tensors."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("tensorspectra")
except PackageNotFoundError:  # pragma: no cover - only used from an unpackaged source tree
    __version__ = "0.1.0"

from tensorspectra.repro import collect_environment, config_hash, set_global_seed

__all__ = ["__version__", "collect_environment", "config_hash", "set_global_seed"]
