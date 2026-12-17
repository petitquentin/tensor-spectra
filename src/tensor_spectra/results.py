"""Typed shapes of in-memory analysis results (before JSON serialization).

These ``TypedDict``s document what ``spectral.analyze_matrix``/``analyze_matrices``,
``analysis.analyze_target``, and ``analysis.run`` return. They are plain ``dict``s at runtime;
``tests/test_results.py`` checks real outputs against them so the types cannot drift from the
code. Blocks whose shape depends on configuration (cross-layer similarity, approximation) are
kept as ``dict[str, Any]``; see ``docs/model-analysis-output.md`` for their fields.
"""

from __future__ import annotations

from typing import Any, TypedDict

import torch

# --- Per-matrix spectral metrics (spectral.engine) -------------------------------------------


class SpectralNorms(TypedDict):
    frobenius: float
    spectral: float
    nuclear: float


class RankDescriptors(TypedDict):
    algebraic: int
    stable: float
    effective_entropy: float
    effective_entropy_squared: float
    numerical: dict[str, int]
    """Rank at each relative tolerance, keyed by ``format(tolerance, "g")``."""


class _DecayFitRequired(TypedDict):
    type: str
    r2: float | None
    index_range: list[int | None]
    n_points: int


class DecayFit(_DecayFitRequired, total=False):
    alpha: float | None
    """Power-law exponent (``type == "power_law"``)."""
    beta: float | None
    """Exponential rate (``type == "exponential"``)."""


class NormSummary(TypedDict):
    max: float
    mean: float
    p50: float
    p99: float


class ColumnNormSummary(NormSummary):
    outlier_count: int
    outlier_threshold: float


class ColumnStatistics(TypedDict):
    dynamic_range: torch.Tensor
    excess_kurtosis: torch.Tensor


class Coherence(TypedDict):
    value: float
    k: int


class SingularVectors(TypedDict):
    left: torch.Tensor
    right: torch.Tensor


class SVDProvenance(TypedDict):
    """How a top-k spectrum was computed (``spectral.randomized.randomized_svd``)."""

    method: str
    """``"randomized"``, or ``"exact"`` when the sketch would span the smaller side."""
    top_k: int
    oversampling: int
    power_iterations: int
    sketch_size: int
    seed: int
    """Seed of this matrix's Gaussian test matrix (derived from the run seed)."""


class _SpectralMetricsRequired(TypedDict):
    shape: list[int]
    analysis_dtype: str
    valid: bool
    issues: list[str]
    spectrum: str
    """``"full"``, ``"truncated@k"``, or ``"unavailable"`` for invalid inputs."""
    norms: SpectralNorms | None
    rank: RankDescriptors | None
    energy_rank: dict[str, int] | None
    condition_number: float | None
    rank_deficient: bool | None
    decay: DecayFit | None
    row_norm_stats: NormSummary | None
    col_norm_stats: ColumnNormSummary | None
    column_stats: ColumnStatistics | None
    row_value_stats: dict[str, torch.Tensor] | None
    col_value_stats: dict[str, torch.Tensor] | None
    coherence: Coherence | None
    singular_vectors: SingularVectors | None


class BiasOffset(TypedDict):
    norm: float
    sqrt_rows_norm: float
    to_sigma1: float | None
    cos_mean: float | None
    residual_mean_norm: float
    cos_v1: float | None


class _OffsetDiagnosticsRequired(TypedDict):
    rows: int
    column_mean_norm: float
    sqrt_rows_mean_norm: float
    mean_to_sigma1: float | None
    mean_energy_fraction: float | None
    cos_u1_ones: float | None
    cos_v1_mean: float | None
    bias: BiasOffset | None


class OffsetDiagnostics(_OffsetDiagnosticsRequired, total=False):
    """``analysis.offset`` block of one token-row matrix (see ``analysis/offset.py``)."""

    bias_reason: str
    """Why ``bias`` is ``None``."""


class WeightBias(TypedDict):
    norm: float
    to_sigma1: float | None
    to_frobenius: float | None
    cos_u1: float | None


class _WeightOffsetDiagnosticsRequired(TypedDict):
    bias: WeightBias | None


class WeightOffsetDiagnostics(_WeightOffsetDiagnosticsRequired, total=False):
    """``analysis.offset`` block of one weight matrix: its output bias."""

    bias_reason: str
    """Why ``bias`` is ``None``."""


class CenteredSpectrum(TypedDict, total=False):
    """Spectrum-derived metrics of the column-centered matrix ``A - 1 mu^T``."""

    shape: list[int]
    valid: bool
    issues: list[str]
    spectrum: str
    singular_values: list[float]
    norms: SpectralNorms | None
    rank: RankDescriptors | None
    energy_rank: dict[str, int] | None
    condition_number: float | None
    rank_deficient: bool | None
    decay: DecayFit | None
    sigma_ratios: dict[str, float | None]


class SpectralMetrics(_SpectralMetricsRequired, total=False):
    singular_values: list[float]
    """Always produced by the engine; dropped from unit results at ``summary`` verbosity."""
    metric_status: dict[str, str]
    """Only for truncated spectra: exactness of each metric (e.g. ``partial_lower_bound``)."""
    svd: SVDProvenance
    """Randomized ``attention_probs`` spectra (``targets.attention_probs.svd: randomized``)."""
    sigma_ratios: dict[str, float | None]
    """``sigma_1 / sigma_k`` keyed by ``k`` when ``analysis.sigma_ratios`` is set."""
    offset: OffsetDiagnostics | WeightOffsetDiagnostics
    """Token-row targets (column mean and bias) and weight targets (output bias) with
    ``analysis.offset.enabled``."""
    centered_spectrum: CenteredSpectrum
    """Also with ``analysis.offset.centered_spectrum``."""


# --- Target-level orchestration (analysis.orchestrator) --------------------------------------


class MetricSummary(TypedDict):
    mean: float | None
    p99: float | None
    count: int
    non_finite_count: int


SummaryByPath = dict[str, MetricSummary]
"""Summary of every scalar metric, keyed by dotted path (e.g. ``"rank.stable"``)."""


class _UnitResultRequired(TypedDict):
    unit: int | None
    axes: dict[str, str]
    flags: dict[str, Any]
    shape: list[int]
    analysis_dtype: str
    valid: bool
    issues: list[str]
    spectrum: str
    norms: SpectralNorms | None
    rank: RankDescriptors | None
    energy_rank: dict[str, int] | None
    condition_number: float | None
    rank_deficient: bool | None
    decay: DecayFit | None
    row_norm_stats: NormSummary | None
    col_norm_stats: ColumnNormSummary | None
    column_stats: ColumnStatistics | None
    row_value_stats: dict[str, torch.Tensor] | None
    col_value_stats: dict[str, torch.Tensor] | None
    coherence: Coherence | None


class UnitResult(_UnitResultRequired, total=False):
    """One matrix in ``per_unit`` results: ``SpectralMetrics`` filtered by output verbosity."""

    singular_values: list[float]
    """Present at ``spectra`` and ``full`` verbosity."""
    singular_vectors: SingularVectors | None
    """Present at ``full`` verbosity only."""
    matrix: torch.Tensor
    """The analyzed matrix, at ``full`` verbosity only."""
    metric_status: dict[str, str]
    svd: SVDProvenance
    sigma_ratios: dict[str, float | None]
    offset: OffsetDiagnostics | WeightOffsetDiagnostics
    centered_spectrum: CenteredSpectrum


class _LayerResultRequired(TypedDict):
    layer: int
    layer_summary: SummaryByPath


class LayerResult(_LayerResultRequired, total=False):
    units: list[UnitResult]
    """``per_unit`` granularity only."""


class CalibrationSample(TypedDict):
    """Benchmark sample whose forward pass provided whitening calibration data.

    Written as ``approximation.low_rank.whitening.calibration_sample`` of whitened targets;
    ``sample_id`` is ``None`` when the sample was read only for calibration (model-only runs).
    """

    sample_id: int | None
    task: str
    source_index: int
    sequence_length: int
    token_length_actual: int


class _TargetResultRequired(TypedDict):
    static: bool
    axes: dict[str, str]
    meta: dict[str, Any]
    granularity: str
    model_summary: SummaryByPath
    cross_layer_trends: dict[str, Any]
    cross_unit_principal_angles: dict[str, Any]
    inter_layer_similarity: dict[str, Any]
    approximation: dict[str, Any]


class TargetResult(_TargetResultRequired, total=False):
    layers: list[LayerResult]
    """Absent at ``per_model`` granularity."""
    composition: dict[str, Any]
    """Present when ``analysis.compose`` is not ``unit`` (see ``analysis.compose``)."""
    rope_comparison: dict[str, Any]
    """``kv_cache.K`` / ``queries.Q`` with ``analysis.rope_comparison`` (``analysis.rope``)."""


class AnalysisSummary(TypedDict):
    target_count: int
    matrix_count: int


class AnalysisResult(TypedDict):
    targets: dict[str, TargetResult]
    cross_target: dict[str, Any]
    summary: AnalysisSummary
