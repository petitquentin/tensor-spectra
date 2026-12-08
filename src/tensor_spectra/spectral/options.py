"""Validated options for the pure spectral engine."""

from __future__ import annotations

from dataclasses import dataclass

from tensor_spectra.config import AnalysisConfig


@dataclass(frozen=True, slots=True)
class SpectralOptions:
    numerical_rank_tol_rel: tuple[float, ...] = (1.0e-1, 1.0e-2, 1.0e-3)
    energy_thresholds: tuple[float, ...] = (0.90, 0.95, 0.99)
    decay_type: str = "power_law"
    decay_index_range: tuple[int, int | None] = (1, None)
    compute_singular_vectors: bool = False
    top_k_vectors: int = 16
    per_row_norms: bool = True
    per_col_norms: bool = True
    per_row_value_stats: bool = False
    per_col_value_stats: bool = False
    sigma_ratios: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.numerical_rank_tol_rel or any(
            tolerance <= 0 or tolerance > 1 for tolerance in self.numerical_rank_tol_rel
        ):
            raise ValueError("numerical rank tolerances must be in (0, 1]")
        if not self.energy_thresholds or any(
            threshold <= 0 or threshold > 1 for threshold in self.energy_thresholds
        ):
            raise ValueError("energy thresholds must be in (0, 1]")
        if self.decay_type not in {"power_law", "exponential"}:
            raise ValueError("decay_type must be 'power_law' or 'exponential'")
        start, end = self.decay_index_range
        if start < 1 or (end is not None and end < start):
            raise ValueError("decay_index_range must be a valid one-based inclusive range")
        if self.top_k_vectors <= 0:
            raise ValueError("top_k_vectors must be positive")
        if any(index < 2 for index in self.sigma_ratios):
            raise ValueError("sigma_ratios indices must be at least 2")

    @classmethod
    def from_analysis_config(cls, config: AnalysisConfig) -> SpectralOptions:
        return cls(
            numerical_rank_tol_rel=tuple(config.numerical_rank_tol_rel),
            energy_thresholds=tuple(config.energy_thresholds),
            decay_type=config.decay_fit.type,
            decay_index_range=config.decay_fit.index_range,
            compute_singular_vectors=config.compute_singular_vectors,
            top_k_vectors=config.top_k_vectors,
            per_row_norms=config.per_row_norms,
            per_col_norms=config.per_col_norms,
            per_row_value_stats=config.per_row_value_stats,
            per_col_value_stats=config.per_col_value_stats,
            sigma_ratios=tuple(sorted(set(config.sigma_ratios))),
        )


def resolve_options(options: SpectralOptions | AnalysisConfig | None) -> SpectralOptions:
    if options is None:
        return SpectralOptions()
    if isinstance(options, AnalysisConfig):
        return SpectralOptions.from_analysis_config(options)
    return options
