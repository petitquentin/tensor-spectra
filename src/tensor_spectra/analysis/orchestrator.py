"""Target-blind orchestration over normalized extraction bundles."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping
from itertools import combinations
from typing import Any, cast

import numpy as np
import torch

from tensor_spectra.approx import analyze_attention_aware, analyze_bundle_approximation
from tensor_spectra.approx.calibration import CalibrationProvider
from tensor_spectra.approx.low_rank import resolve_ranks
from tensor_spectra.approx.orchestrator import approximation_skip_reason
from tensor_spectra.config import TensorSpectraConfig
from tensor_spectra.extraction import MatrixRecord, TargetBundle
from tensor_spectra.results import AnalysisResult, CalibrationSample, TargetResult
from tensor_spectra.spectral import (
    SpectralOptions,
    analyze_matrices,
    analyze_truncated,
    randomized_svd,
)
from tensor_spectra.spectral.decomposition import (
    GRAM_MIN_SIDE,
    Decomposition,
    DecompositionCache,
)

from .compose import compose_bundle
from .crosslayer import analyze_cross_layer, cross_target_agreement
from .offset import attach_offset_diagnostics
from .rope import rope_comparison_for
from .subspaces import principal_angles


class AnalysisError(ValueError):
    """Raised when bundles cannot be orchestrated consistently."""


def _normalize_bundles(
    bundles: Mapping[str, TargetBundle] | Iterable[TargetBundle],
) -> list[TargetBundle]:
    if isinstance(bundles, Mapping):
        normalized = list(bundles.values())
        for key, bundle in bundles.items():
            if key != bundle.target:
                raise AnalysisError(f"bundle mapping key '{key}' does not match '{bundle.target}'")
    else:
        normalized = list(bundles)
    if len({bundle.target for bundle in normalized}) != len(normalized):
        raise AnalysisError("each target may appear in at most one bundle")
    return normalized


# Per-matrix blocks that describe how a metric was computed, not a metric to summarize.
_NOT_METRICS = frozenset({"svd"})


def _flatten_scalars(value: Any, prefix: str = "") -> dict[str, float]:
    flattened: dict[str, float] = {}
    if isinstance(value, Mapping):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            if key in _NOT_METRICS:
                continue
            if key == "condition_number" and value.get("rank_deficient") is True:
                # Beyond the float32 resolution: summarized as non-finite, not averaged.
                child = math.inf
            flattened.update(_flatten_scalars(child, path))
    elif isinstance(value, (int, float, np.number)) and not isinstance(value, (bool, np.bool_)):
        flattened[prefix] = float(value)
    return flattened


def _aggregate(metrics: Iterable[dict[str, Any]]) -> dict[str, dict[str, float | int | None]]:
    values_by_path: dict[str, list[float]] = defaultdict(list)
    for metric in metrics:
        for path, value in _flatten_scalars(metric).items():
            values_by_path[path].append(value)

    summary: dict[str, dict[str, float | int | None]] = {}
    for path, values in sorted(values_by_path.items()):
        finite = np.asarray([value for value in values if math.isfinite(value)], dtype=np.float64)
        summary[path] = {
            "mean": float(finite.mean()) if len(finite) else None,
            "p99": float(np.quantile(finite, 0.99)) if len(finite) else None,
            "count": len(finite),
            "non_finite_count": len(values) - len(finite),
        }
    return summary


def _visible_metrics(
    metrics: dict[str, Any], record: MatrixRecord, verbosity: str
) -> dict[str, Any]:
    visible = dict(metrics)
    if verbosity == "summary":
        visible.pop("singular_values", None)
    if verbosity != "full":
        visible.pop("singular_vectors", None)
    if verbosity == "full":
        visible["matrix"] = record.matrix.detach()
    return visible


def _cross_unit_angles(
    records_by_layer: dict[int, list[tuple[MatrixRecord, dict[str, Any]]]],
    config: TensorSpectraConfig,
) -> dict[str, Any]:
    if not config.analysis.cross_unit_principal_angles:
        return {"enabled": False, "reason": "cross_unit_principal_angles is disabled"}
    if not config.analysis.compute_singular_vectors:
        return {"enabled": False, "reason": "compute_singular_vectors is disabled"}

    by_layer: list[dict[str, Any]] = []
    for layer, items in sorted(records_by_layer.items()):
        pairs: list[dict[str, Any]] = []
        for (record_a, metrics_a), (record_b, metrics_b) in combinations(items, 2):
            vectors_a = metrics_a.get("singular_vectors")
            vectors_b = metrics_b.get("singular_vectors")
            if vectors_a is None or vectors_b is None:
                continue
            angles = principal_angles(
                vectors_a["left"],
                vectors_b["left"],
                top_k=config.analysis.top_k_vectors,
            )
            pairs.append(
                {
                    "unit_a": record_a.unit,
                    "unit_b": record_b.unit,
                    "angles": angles.detach().cpu().tolist(),
                    "mean": float(angles.mean().item()) if len(angles) else None,
                }
            )
        finite_means = [pair["mean"] for pair in pairs if pair["mean"] is not None]
        layer_result: dict[str, Any] = {
            "layer": layer,
            "mean": float(np.mean(finite_means)) if finite_means else None,
            "pair_count": len(pairs),
        }
        if config.analysis.granularity == "per_unit":
            layer_result["pairs"] = pairs
        by_layer.append(layer_result)
    return {
        "enabled": True,
        "top_k": config.analysis.top_k_vectors,
        "by_layer": by_layer,
    }


def _trend(
    layer_summaries: dict[int, dict[str, dict[str, float | int | None]]], path: str
) -> list[dict[str, Any]]:
    return [
        {"layer": layer, **summary[path]}
        for layer, summary in sorted(layer_summaries.items())
        if path in summary
    ]


def _cross_layer_trends(
    layer_summaries: dict[int, dict[str, dict[str, float | int | None]]],
    options: SpectralOptions,
) -> dict[str, Any]:
    return {
        "stable_rank": _trend(layer_summaries, "rank.stable"),
        "effective_entropy": _trend(layer_summaries, "rank.effective_entropy"),
        "energy_rank": {
            format(threshold, "g"): _trend(layer_summaries, f"energy_rank.{format(threshold, 'g')}")
            for threshold in options.energy_thresholds
        },
    }


def _decomposition_cache(config: TensorSpectraConfig) -> DecompositionCache:
    """A cache whose decompositions keep enough vectors for cross-layer and approximation."""

    def rank_for(shape: tuple[int, int]) -> int:
        rank = config.cross_layer.top_k_subspace if config.cross_layer.enabled else 0
        if config.approximation.enabled:
            rank = max(rank, *resolve_ranks(config.approximation.low_rank.ranks, shape))
        return rank

    return DecompositionCache(rank_for)


def _shared_spectral_decompositions(
    bundle: TargetBundle,
    records: list[MatrixRecord],
    config: TensorSpectraConfig,
    options: SpectralOptions,
    decompositions: DecompositionCache,
) -> list[Decomposition | None] | None:
    """Float64 decompositions the spectral stage can reuse instead of its own fp32 SVD.

    Approximation decomposes every record of its targets in float64 anyway; for large
    matrices (smaller side at least ``GRAM_MIN_SIDE``) the spectral stage computes that
    decomposition first, through the shared cache, and skips its fp32 SVD. Small matrices,
    cheap in a batched fp32 SVD, keep it and add nothing to the cache.
    """
    if approximation_skip_reason(bundle.target, config) is not None:
        return None
    rank = options.top_k_vectors if options.compute_singular_vectors else 0
    shared = [
        decompositions.get(record.matrix, rank)
        if min(record.matrix.shape) >= GRAM_MIN_SIDE
        else None
        for record in records
    ]
    return shared if any(item is not None for item in shared) else None


def _randomized_metrics(
    record: MatrixRecord, config: TensorSpectraConfig, options: SpectralOptions
) -> dict[str, Any]:
    """Top-k randomized spectrum, exact row/column statistics and the SVD provenance."""
    settings = config.targets.attention_probs
    svd = randomized_svd(
        record.matrix,
        settings.top_k,
        seed=config.seed + 1_000_003 * record.layer + (record.unit or 0),
        oversampling=settings.oversampling,
        power_iterations=settings.power_iterations,
        compute_vectors=options.compute_singular_vectors,
    )
    metrics = cast(
        dict[str, Any],
        analyze_truncated(record.matrix, svd.values, options, left=svd.left, right_h=svd.right_h),
    )
    metrics["svd"] = svd.provenance
    return metrics


def _analyze_target(
    bundle: TargetBundle,
    config: TensorSpectraConfig,
    options: SpectralOptions,
    calibration: CalibrationProvider | None = None,
) -> dict[str, Any]:
    # Spectra, cross-layer analysis and approximation read the composed matrices; the joint
    # attention-aware analysis (attach_attention_aware) and the RoPE comparison keep reading
    # the per-head bundles.
    rope_comparison = rope_comparison_for(bundle, config, options)
    bundle, composition = compose_bundle(
        bundle, config.analysis.compose, config.analysis.layer_group_size
    )
    records_by_layer: dict[int, list[tuple[MatrixRecord, dict[str, Any]]]] = defaultdict(list)
    all_metrics: list[dict[str, Any]] = []
    # The spectral stage, cross-layer analysis and approximation share float64 decompositions.
    decompositions = _decomposition_cache(config)
    ordered = sorted(
        bundle.records,
        key=lambda item: (item.layer, -1 if item.unit is None else item.unit),
    )
    if bundle.target == "attention_probs" and config.targets.attention_probs.svd == "randomized":
        spectra = [_randomized_metrics(record, config, options) for record in ordered]
    else:
        # One batched engine call per target: same-shape matrices share SVD/stat kernels.
        spectra = analyze_matrices(
            [record.matrix for record in ordered],
            options,
            _shared_spectral_decompositions(bundle, ordered, config, options, decompositions),
        )
    attach_offset_diagnostics(bundle, ordered, spectra, config, options, decompositions)
    for record, metrics in zip(ordered, spectra, strict=True):
        if config.output.verbosity == "summary":
            metrics.pop("singular_values", None)
        records_by_layer[record.layer].append((record, metrics))
        all_metrics.append(metrics)

    layer_summaries = {
        layer: _aggregate(metrics for _, metrics in items)
        for layer, items in records_by_layer.items()
    }
    target_result: dict[str, Any] = {
        "static": bundle.static,
        "axes": dict(bundle.records[0].axes),
        "meta": dict(bundle.meta),
        "granularity": config.analysis.granularity,
        **({"composition": composition} if composition is not None else {}),
        "model_summary": _aggregate(all_metrics),
        "cross_layer_trends": _cross_layer_trends(layer_summaries, options)
        if config.analysis.cross_layer_summary
        else {},
        "cross_unit_principal_angles": _cross_unit_angles(records_by_layer, config),
        "inter_layer_similarity": analyze_cross_layer(bundle, config, decompositions),
        "approximation": analyze_bundle_approximation(bundle, config, calibration, decompositions),
    }
    if rope_comparison is not None:
        target_result["rope_comparison"] = rope_comparison

    if config.analysis.granularity != "per_model":
        layers: list[dict[str, Any]] = []
        for layer, items in sorted(records_by_layer.items()):
            layer_result: dict[str, Any] = {
                "layer": layer,
                "layer_summary": layer_summaries[layer],
            }
            if config.analysis.granularity == "per_unit":
                layer_result["units"] = [
                    {
                        "unit": record.unit,
                        "axes": dict(record.axes),
                        "flags": dict(record.flags),
                        **_visible_metrics(metrics, record, config.output.verbosity),
                    }
                    for record, metrics in items
                ]
            layers.append(layer_result)
        target_result["layers"] = layers
    return target_result


def analyze_target(
    bundle: TargetBundle,
    config: TensorSpectraConfig,
    calibration: CalibrationProvider | None = None,
) -> TargetResult:
    """Analyze one target bundle (spectra, trends, cross-layer, reconstruction curves).

    Attention-aware approximation needs Q/K/V jointly; see :func:`attach_attention_aware`.
    Whitened low-rank curves read their calibration from ``calibration``, built over all of
    the sample's bundles with :func:`calibration_for`.
    """
    return cast(
        TargetResult,
        _analyze_target(
            bundle, config, SpectralOptions.from_analysis_config(config.analysis), calibration
        ),
    )


def calibration_for(
    bundles: Mapping[str, TargetBundle],
    config: TensorSpectraConfig,
    sample: CalibrationSample | None = None,
) -> CalibrationProvider | None:
    """Whitening calibration over one sample's bundles, or ``None`` when whitening is off.

    ``sample`` describes the benchmark sample those bundles were captured from; whitening
    blocks then report it as ``calibration_sample``.
    """
    return CalibrationProvider(bundles, config, sample) if config.whitened_targets() else None


def attach_attention_aware(
    targets: Mapping[str, TargetResult] | dict[str, dict[str, Any]],
    bundles: Mapping[str, TargetBundle],
    config: TensorSpectraConfig,
) -> None:
    """Compute the joint Q/K/V attention-aware analysis and attach it to K and V results."""
    functional = analyze_attention_aware(dict(bundles), config)
    for target in ("kv_cache.K", "kv_cache.V"):
        result = targets.get(target)
        approximation = result.get("approximation") if result is not None else None
        if isinstance(approximation, dict) and approximation.get("enabled"):
            approximation["attention_aware"] = functional


def run(
    bundles: Mapping[str, TargetBundle] | Iterable[TargetBundle],
    config: TensorSpectraConfig,
) -> AnalysisResult:
    """Apply the spectral engine over every target/layer/unit in normalized bundles."""
    normalized = _normalize_bundles(bundles)
    options = SpectralOptions.from_analysis_config(config.analysis)
    by_target = {bundle.target: bundle for bundle in normalized}
    calibration = calibration_for(by_target, config)
    targets = {
        bundle.target: _analyze_target(bundle, config, options, calibration)
        for bundle in normalized
    }
    attach_attention_aware(targets, {bundle.target: bundle for bundle in normalized}, config)
    return {
        "targets": cast(dict[str, TargetResult], targets),
        "cross_target": cross_target_agreement(targets),
        "summary": {
            "target_count": len(normalized),
            "matrix_count": sum(len(bundle.records) for bundle in normalized),
        },
    }


def estimate_result_bytes(value: Any) -> int:
    """Estimate retained numeric payload bytes for result-budget regression tests."""
    if isinstance(value, torch.Tensor):
        return value.nelement() * value.element_size()
    if isinstance(value, np.ndarray):
        return value.nbytes
    if isinstance(value, Mapping):
        return sum(
            estimate_result_bytes(key) + estimate_result_bytes(item) for key, item in value.items()
        )
    if isinstance(value, (list, tuple)):
        return sum(estimate_result_bytes(item) for item in value)
    if isinstance(value, str):
        return len(value.encode("utf-8"))
    if isinstance(value, (int, float, bool)):
        return 8
    return 0
