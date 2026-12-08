"""Pluggable deterministic benchmark adapters."""

from tensor_spectra.config import TensorSpectraConfig
from tensor_spectra.data.base import (
    BenchmarkAdapter,
    BenchmarkError,
    BenchmarkRegistry,
    TokenizerLike,
    UnknownBenchmarkError,
    is_static_only,
)
from tensor_spectra.data.records import BenchmarkSample, SampleValidationError
from tensor_spectra.data.ruler import RulerAdapter
from tensor_spectra.data.synthetic import NATURAL_LENGTH_TOLERANCE, SyntheticAdapter

default_registry = BenchmarkRegistry()
default_registry.register("synthetic", SyntheticAdapter)
default_registry.register("ruler", RulerAdapter)


def build_benchmark_adapter(
    config: TensorSpectraConfig,
    tokenizer: TokenizerLike | None,
    *,
    registry: BenchmarkRegistry | None = None,
) -> BenchmarkAdapter | None:
    """Build the configured adapter, or bypass data entirely for static-only runs.

    A static-only run still needs data when its weights are whitened: the benchmark then
    supplies the calibration inputs.
    """
    if is_static_only(config) and not config.whitened_targets():
        return None
    if tokenizer is None:
        raise BenchmarkError("an activation-target benchmark requires a tokenizer")
    active_registry = registry or default_registry
    return active_registry.create(config.data.benchmark, config, tokenizer)


def load_benchmark_samples(
    config: TensorSpectraConfig,
    tokenizer: TokenizerLike | None,
    *,
    registry: BenchmarkRegistry | None = None,
) -> list[BenchmarkSample]:
    """Materialize every task, then every sequence length, in deterministic order."""
    adapter = build_benchmark_adapter(config, tokenizer, registry=registry)
    if adapter is None:
        return []
    return [
        sample
        for task in config.data.tasks
        for target_length in config.data.sequence_lengths
        for sample in adapter.samples(target_length, task)
    ]


__all__ = [
    "NATURAL_LENGTH_TOLERANCE",
    "BenchmarkAdapter",
    "BenchmarkError",
    "BenchmarkRegistry",
    "BenchmarkSample",
    "RulerAdapter",
    "SampleValidationError",
    "SyntheticAdapter",
    "TokenizerLike",
    "UnknownBenchmarkError",
    "build_benchmark_adapter",
    "default_registry",
    "is_static_only",
    "load_benchmark_samples",
]
