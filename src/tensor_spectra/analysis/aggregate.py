"""Run-level aggregation of per-sample activation-target results.

Every activation target is analyzed once per benchmark sample. This module folds those
per-sample results into the run-level ``aggregates`` block of the result document:

- ``per_target``: one aggregate per target over every successful sample;
- ``by_sequence_length``: the same aggregate per requested sequence length;
- ``cross_target``: cluster-label agreement between the aggregated targets.

Aggregation policy:

- scalars and curves report ``mean``, ``std`` (population) and ``count`` over the samples
  that measured them; non-finite and missing values are left out of every statistic;
- curves are aligned on their x-axis (rank, bit width, budget, layer), since resolved ranks
  can differ between sequence lengths;
- inter-layer similarity matrices and adjacent-layer curves are averaged element-wise over
  samples sharing the same layer set, and the clustering is recomputed on the mean matrix
  with the configured clustering options.

Static (``weights.*``) targets do not depend on the input and live once under
``model_level``; they are not aggregated here.
"""

from __future__ import annotations

import math
import warnings
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from tensor_spectra.config import TensorSpectraConfig

from .crosslayer import (
    CrossLayerError,
    cluster_similarity,
    clustering_metric,
    cross_target_agreement,
)


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def scalar_stats(values: Iterable[Any]) -> dict[str, float | int | None]:
    """Mean, population standard deviation, and count of the finite values."""
    finite = [number for value in values if (number := _finite(value)) is not None]
    if not finite:
        return {"mean": None, "std": None, "count": 0}
    array = np.asarray(finite, dtype=np.float64)
    return {"mean": float(array.mean()), "std": float(array.std()), "count": len(finite)}


def curve_stats(
    blocks: Sequence[Mapping[str, Any]], x_key: str, y_keys: Iterable[str]
) -> dict[str, Any]:
    """Aggregate ``y`` curves of several blocks point-wise, aligned on their ``x`` values."""
    xs = sorted({x for block in blocks for x in (block.get(x_key) or []) if _finite(x) is not None})
    result: dict[str, Any] = {x_key: xs}
    for y_key in y_keys:
        by_x: dict[Any, list[Any]] = defaultdict(list)
        present = False
        for block in blocks:
            x_values = block.get(x_key) or []
            y_values = block.get(y_key)
            if not isinstance(y_values, (list, tuple)) or len(y_values) != len(x_values):
                continue
            present = True
            for x, y in zip(x_values, y_values, strict=True):
                by_x[x].append(y)
        if not present:
            continue
        stats = [scalar_stats(by_x.get(x, [])) for x in xs]
        result[y_key] = {name: [item[name] for item in stats] for name in ("mean", "std", "count")}
    return result


def _layer_trend(series: Sequence[Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    by_layer: dict[int, list[Any]] = defaultdict(list)
    for entries in series:
        for entry in entries:
            if isinstance(entry, Mapping) and isinstance(entry.get("layer"), int):
                by_layer[entry["layer"]].append(entry.get("mean"))
    return [{"layer": layer, **scalar_stats(by_layer[layer])} for layer in sorted(by_layer)]


def _cross_layer_trends(targets: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    trends = [target.get("cross_layer_trends") or {} for target in targets]
    result: dict[str, Any] = {}
    for name in ("stable_rank", "effective_entropy"):
        series = [trend[name] for trend in trends if isinstance(trend.get(name), list)]
        if series:
            result[name] = _layer_trend(series)
    thresholds = sorted(
        {key for trend in trends for key in (trend.get("energy_rank") or {})}, key=float
    )
    if thresholds:
        result["energy_rank"] = {
            threshold: _layer_trend(
                [
                    trend["energy_rank"][threshold]
                    for trend in trends
                    if isinstance((trend.get("energy_rank") or {}).get(threshold), list)
                ]
            )
            for threshold in thresholds
        }
    return result


def _model_summary(targets: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    summaries = [target.get("model_summary") or {} for target in targets]
    metrics = sorted({metric for summary in summaries for metric in summary})
    return {
        metric: scalar_stats(
            summary[metric].get("mean")
            for summary in summaries
            if isinstance(summary.get(metric), Mapping)
        )
        for metric in metrics
    }


def _matrix_mean(blocks: Sequence[Mapping[str, Any]], key: str) -> tuple[Any, Any] | None:
    arrays = []
    for block in blocks:
        value = block.get(key)
        if value is None:
            continue
        array = np.asarray(value, dtype=np.float64)
        arrays.append(np.where(np.isfinite(array), array, np.nan))
    if not arrays or len({array.shape for array in arrays}) != 1:
        return None
    stacked = np.stack(arrays)
    # All-NaN entries stay NaN (serialized as null); silence numpy's empty-slice warning.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        mean = np.nanmean(stacked, axis=0)
        std = np.nanstd(stacked, axis=0)
    return mean, std


def _measure_aggregate(blocks: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    layer_sets = Counter(tuple(block.get("layers") or ()) for block in blocks)
    if not layer_sets:
        return None
    layers, _ = layer_sets.most_common(1)[0]
    matching = [block for block in blocks if tuple(block.get("layers") or ()) == layers]
    matrix = _matrix_mean(matching, "matrix")
    if matrix is None:
        return None
    result: dict[str, Any] = {
        "layers": list(layers),
        "sample_count": len(matching),
        "matrix": matrix[0].tolist(),
        "matrix_std": matrix[1].tolist(),
    }
    adjacent = _matrix_mean(matching, "adjacent_curve")
    if adjacent is not None:
        result["adjacent_curve"] = adjacent[0].tolist()
        result["adjacent_curve_std"] = adjacent[1].tolist()
    return result


def _inter_layer(
    targets: Sequence[Mapping[str, Any]], config: TensorSpectraConfig
) -> dict[str, Any]:
    blocks = [
        block
        for target in targets
        if isinstance(block := target.get("inter_layer_similarity"), Mapping)
        and block.get("enabled")
    ]
    if not blocks:
        return {"enabled": False, "reason": "no sample computed inter-layer similarity"}
    names = sorted({name for block in blocks for name in (block.get("measures") or {})})
    measures: dict[str, Any] = {}
    for name in names:
        aggregated = _measure_aggregate(
            [
                block["measures"][name]
                for block in blocks
                if isinstance(block["measures"].get(name), Mapping)
                and "matrix" in block["measures"][name]
            ]
        )
        if aggregated is not None:
            measures[name] = aggregated
    result: dict[str, Any] = {"enabled": True, "measures": measures}
    primary = blocks[0].get("measure")
    if primary in measures:
        result.update(
            {
                "measure": primary,
                "layers": measures[primary]["layers"],
                "matrix": measures[primary]["matrix"],
                "adjacent_curve": measures[primary].get("adjacent_curve", []),
            }
        )
    clustering_config = config.cross_layer.clustering
    metric = clustering_metric(config, static=targets[0].get("static") is True)
    source = measures.get(metric)
    if source is None:
        result["clustering"] = {
            "enabled": False,
            "measure": metric,
            "reason": "the clustering measure was not computed for this target",
        }
        return result
    mean = np.asarray(source["matrix"], dtype=np.float64)
    if not np.isfinite(mean).all():
        result["clustering"] = {
            "enabled": False,
            "measure": metric,
            "reason": "the mean similarity matrix has missing entries",
        }
        return result
    try:
        clustering = cluster_similarity(
            mean,
            method=clustering_config.method,
            linkage_method=clustering_config.linkage,
            select_k=clustering_config.select_k,
            fixed_k=clustering_config.fixed_k,
            seed=config.seed,
        )
    except CrossLayerError as exc:
        result["clustering"] = {
            "enabled": False,
            "measure": metric,
            "reason": str(exc),
        }
        return result
    result["clustering"] = {
        "enabled": True,
        "measure": metric,
        "source": "mean similarity matrix",
        **clustering,
    }
    result["layers"] = source["layers"]
    return result


_APPROXIMATION_CURVES: dict[str, tuple[str, tuple[str, ...]]] = {
    "low_rank": ("ranks", ("frobenius_error", "spectral_error", "energy_retained")),
    "quantization": ("bits", ("frobenius_error", "mse", "sqnr_db")),
    "combined": ("budgets_bits_per_value", ("best_error",)),
}


def _approximation(targets: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    blocks = [
        block
        for target in targets
        if isinstance(block := target.get("approximation"), Mapping) and block.get("enabled")
    ]
    if not blocks:
        return {"enabled": False, "reason": "no sample computed approximation curves"}
    result: dict[str, Any] = {"enabled": True, "sample_count": len(blocks)}
    for section, (x_key, y_keys) in _APPROXIMATION_CURVES.items():
        sections = [block[section] for block in blocks if isinstance(block.get(section), Mapping)]
        sections = [item for item in sections if item.get(x_key)]
        if not sections:
            continue
        aggregated = curve_stats(sections, x_key, y_keys)
        for key in ("scheme", "granularity", "centered", "factors"):
            if key in sections[0]:
                aggregated[key] = sections[0][key]
        if section == "combined":
            # Errors at each sample's shared operating point (one rank and width per target).
            shared = [
                {x_key: item["shared"].get(x_key), "best_error": item["shared"].get("best_error")}
                for item in sections
                if isinstance(item.get("shared"), Mapping)
            ]
            if shared:
                aggregated["shared"] = curve_stats(shared, x_key, ("best_error",))
        if section == "low_rank":
            aggregated["k_0.95_mean"] = scalar_stats(item.get("k_0.95_mean") for item in sections)
            # A whitening block shares the ranks of its low-rank block and does not repeat them.
            whitened = [
                {x_key: item.get(x_key), **item["whitening"]}
                for item in sections
                if isinstance(item.get("whitening"), Mapping) and item["whitening"].get("enabled")
            ]
            if whitened:
                aggregated["whitening"] = {
                    "enabled": True,
                    "source": whitened[0].get("source"),
                    "side": whitened[0].get("side"),
                    "k_0.95_mean": scalar_stats(item.get("k_0.95_mean") for item in whitened),
                    **curve_stats(whitened, x_key, y_keys),
                }
        result[section] = aggregated
    functional = [
        block["attention_aware"]
        for block in blocks
        if isinstance(block.get("attention_aware"), Mapping)
        and block["attention_aware"].get("enabled")
    ]
    if functional:
        # The keys-only / values-only curves exist only with attention_aware.separate_kv.
        metrics = (
            "logit_error",
            "attention_output_error",
            "attention_output_error_keys_only",
            "attention_output_error_values_only",
        )
        result["attention_aware"] = {
            "enabled": True,
            **({"centered": True} if functional[0].get("centered") else {}),
            **({"key_space": key_space} if (key_space := functional[0].get("key_space")) else {}),
            **(
                {"attention_model": model}
                if (model := functional[0].get("attention_model"))
                else {}
            ),
            **(
                {"attention_output_reason": reason}
                if (reason := functional[0].get("attention_output_reason"))
                else {}
            ),
            "low_rank": curve_stats([item["low_rank"] for item in functional], "ranks", metrics),
            "quantization": curve_stats(
                [item["quantization"] for item in functional], "bits", metrics
            ),
        }
    return result


def _rope_comparison(targets: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Per-sample RoPE-comparison means folded into ``{mean, std, count}`` per metric."""
    summaries = [
        block["summary"]
        for target in targets
        if isinstance(block := target.get("rope_comparison"), Mapping) and block.get("enabled")
    ]
    if not summaries:
        return None
    sides = {
        side: {
            path: scalar_stats(summary[side].get(path) for summary in summaries)
            for path in sorted({path for summary in summaries for path in summary[side]})
        }
        for side in ("pre", "post")
    }
    return {
        "enabled": True,
        "sample_count": len(summaries),
        **sides,
        "spectrum_relative_change": scalar_stats(
            summary["spectrum_relative_change"]["mean"] for summary in summaries
        ),
    }


def aggregate_target(
    targets: Sequence[Mapping[str, Any]], config: TensorSpectraConfig
) -> dict[str, Any]:
    """Aggregate one target's per-sample results (see the module docstring for the policy)."""
    composition = targets[0].get("composition") if targets else None
    rope_comparison = _rope_comparison(targets)
    return {
        "sample_count": len(targets),
        **({"composition": composition} if composition is not None else {}),
        "model_summary": _model_summary(targets),
        "cross_layer_trends": _cross_layer_trends(targets),
        "inter_layer_similarity": _inter_layer(targets, config),
        "approximation": _approximation(targets),
        **({"rope_comparison": rope_comparison} if rope_comparison is not None else {}),
    }


def _per_target(
    samples: Sequence[Mapping[str, Any]], config: TensorSpectraConfig
) -> dict[str, Any]:
    by_target: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for sample in samples:
        for name, result in (sample.get("targets") or {}).items():
            if isinstance(result, Mapping) and result.get("static") is not True:
                by_target[name].append(result)
    return {name: aggregate_target(results, config) for name, results in sorted(by_target.items())}


def aggregate_samples(
    samples: Sequence[Mapping[str, Any]], config: TensorSpectraConfig
) -> dict[str, Any]:
    """Fold per-sample results into ``per_target``, ``by_sequence_length``, ``cross_target``.

    Each sample is a mapping with ``targets`` (activation target results),
    ``sequence_length`` (the requested length) and ``task``, used for grouping. Runs over
    several tasks also get ``by_task``.
    """
    per_target = _per_target(samples, config)
    by_length: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for sample in samples:
        length = sample.get("sequence_length")
        if isinstance(length, int):
            by_length[length].append(sample)
        task = sample.get("task")
        if isinstance(task, str):
            by_task[task].append(sample)
    # Written for runs configured over several tasks (otherwise it repeats per_target), even
    # when the samples of all but one task failed.
    task_block = (
        {
            "by_task": {
                task: {
                    "sample_count": len(group),
                    "per_target": (grouped_task := _per_target(group, config)),
                    "cross_target": cross_target_agreement(grouped_task),
                }
                for task, group in sorted(by_task.items())
            }
        }
        if len(by_task) > 1 or (by_task and len(config.data.tasks) > 1)
        else {}
    )
    return {
        **task_block,
        "per_target": per_target,
        "cross_target": cross_target_agreement(per_target),
        "by_sequence_length": {
            str(length): {
                "sample_count": len(group),
                "per_target": (grouped := _per_target(group, config)),
                "cross_target": cross_target_agreement(grouped),
            }
            for length, group in sorted(by_length.items())
        },
    }
