"""Pure selectors that turn schema-valid result documents into plot-ready data."""

from __future__ import annotations

import warnings
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tensor_spectra.logging import ResultValidationError, read, resolve_array


class VisualizationWarning(UserWarning):
    """A non-fatal missing visualization input."""


@dataclass(frozen=True, slots=True)
class ViewFilters:
    targets: frozenset[str] | None = None
    models: frozenset[str] | None = None
    sequence_lengths: frozenset[int] | None = None
    layers: frozenset[int] | None = None
    units: frozenset[int] | None = None


@dataclass(frozen=True, slots=True)
class ResultRun:
    path: Path
    document: dict[str, Any]
    model: str


@dataclass(frozen=True, slots=True)
class TargetOccurrence:
    run: ResultRun
    target: str
    result: dict[str, Any]
    sequence_length: int | None
    sample_id: int | None
    static: bool


RANK_METRIC_PATHS: dict[str, tuple[str, ...]] = {
    "effective_rank": ("rank", "effective_entropy"),
    "stable_rank": ("rank", "stable"),
    "energy_rank_0.95": ("energy_rank", "0.95"),
    "condition_number": ("condition_number",),
    "decay_alpha": ("decay", "alpha"),
    "decay_r2": ("decay", "r2"),
}


def _nested_value(value: Any, path: tuple[str, ...]) -> float | None:
    current = value
    for key in path:
        current = current.get(key) if isinstance(current, dict) else None
    if isinstance(current, (int, float)) and np.isfinite(current):
        return float(current)
    return None


def _rank_capacity(occurrence: TargetOccurrence, unit: dict[str, Any] | None = None) -> int | None:
    shape = unit.get("shape") if isinstance(unit, dict) else None
    if not (isinstance(shape, list) and len(shape) == 2):
        meta = occurrence.result.get("meta", {})
        shape = [meta.get("R"), meta.get("C")]
    if not all(isinstance(value, int) and value > 0 for value in shape):
        return None
    return min(shape)


def _condition_key(occurrence: TargetOccurrence) -> tuple[str, int | None]:
    return occurrence.run.model, occurrence.sequence_length


def representative_occurrences(
    occurrences: Sequence[TargetOccurrence],
) -> list[TargetOccurrence]:
    """Select one explicit model/length condition, retaining its replicate samples.

    Condition-specific plots cannot meaningfully average matrices from different model
    architectures or sequence lengths. The longest available activation condition is the
    most informative default; filters can be used to request another condition.
    """
    if not occurrences:
        return []
    grouped: dict[tuple[str, int | None], list[TargetOccurrence]] = defaultdict(list)
    for occurrence in occurrences:
        grouped[_condition_key(occurrence)].append(occurrence)
    selected_key = max(
        grouped,
        key=lambda key: (-1 if key[1] is None else key[1], key[0]),
    )
    return sorted(
        grouped[selected_key],
        key=lambda item: -1 if item.sample_id is None else item.sample_id,
    )


def condition_label(occurrences: Sequence[TargetOccurrence]) -> str:
    """Return a concise label for a condition selected by ``representative_occurrences``."""
    if not occurrences:
        return "no condition"
    model, length = _condition_key(occurrences[0])
    length_label = "static" if length is None else f"S={length:g}"
    replicate_label = f", n={len(occurrences)}" if len(occurrences) > 1 else ""
    return f"{model}, {length_label}{replicate_label}"


def _distribution(values: Sequence[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "q10": float(np.quantile(array, 0.10)),
        "q90": float(np.quantile(array, 0.90)),
        "count": len(array),
    }


def discover_result_paths(inputs: Sequence[str | Path]) -> list[Path]:
    """Expand JSON files and directories into a deterministic result-path list."""
    discovered: set[Path] = set()
    for raw_path in inputs:
        path = Path(raw_path)
        if path.is_file():
            discovered.add(path.resolve())
        elif path.is_dir():
            discovered.update(candidate.resolve() for candidate in path.rglob("*.json"))
        else:
            raise ResultValidationError(f"visualization input does not exist: {path}")
    if not discovered:
        raise ResultValidationError("no result JSON files were found")
    return sorted(discovered)


def load_results(inputs: Sequence[str | Path]) -> list[ResultRun]:
    """Read and schema-validate every selected result before plotting."""
    runs = []
    for path in discover_result_paths(inputs):
        document = read(path)
        metadata = document["run"].get("model_metadata", {})
        configured_model = document["run"].get("config", {}).get("model", {}).get("hf_id")
        model = metadata.get("hf_id") or configured_model or "unknown-model"
        runs.append(ResultRun(path, document, str(model)))
    return runs


def select_targets(
    runs: Iterable[ResultRun], filters: ViewFilters | None = None
) -> dict[str, list[TargetOccurrence]]:
    """Group filtered static and per-sample target results by target name."""
    active = filters or ViewFilters()
    grouped: dict[str, list[TargetOccurrence]] = defaultdict(list)
    for run in runs:
        if active.models is not None and run.model not in active.models:
            continue
        for target, result in run.document["model_level"]["targets"].items():
            if active.targets is None or target in active.targets:
                grouped[target].append(TargetOccurrence(run, target, result, None, None, True))
        for sample in run.document["samples"]:
            length = sample["sequence_length"]
            if active.sequence_lengths is not None and length not in active.sequence_lengths:
                continue
            for target, result in sample["targets"].items():
                if active.targets is None or target in active.targets:
                    grouped[target].append(
                        TargetOccurrence(
                            run,
                            target,
                            result,
                            length,
                            sample["sample_id"],
                            False,
                        )
                    )
    return dict(sorted(grouped.items()))


def iter_units(
    occurrence: TargetOccurrence, filters: ViewFilters | None = None
) -> Iterable[tuple[int, dict[str, Any]]]:
    active = filters or ViewFilters()
    for layer in occurrence.result.get("layers", []):
        layer_index = layer["layer"]
        if active.layers is not None and layer_index not in active.layers:
            continue
        for unit in layer.get("units", []):
            unit_index = unit.get("unit")
            if active.units is not None and unit_index not in active.units:
                continue
            yield layer_index, unit


def _array_value(unit: dict[str, Any], key: str, result_path: Path) -> np.ndarray | None:
    inline = unit.get(key)
    if isinstance(inline, list):
        return np.asarray(inline, dtype=np.float64)
    reference = unit.get(f"{key}_ref")
    if isinstance(reference, str):
        try:
            return resolve_array(reference, result_path).astype(np.float64, copy=False)
        except ResultValidationError as exc:
            warnings.warn(str(exc), VisualizationWarning, stacklevel=2)
    return None


def spectrum_series(
    occurrences: Sequence[TargetOccurrence], filters: ViewFilters | None = None
) -> list[dict[str, Any]]:
    series = []
    for occurrence in occurrences:
        for layer, unit in iter_units(occurrence, filters):
            values = _array_value(unit, "singular_values", occurrence.run.path)
            if values is None or not len(values):
                continue
            series.append(
                {
                    "layer": layer,
                    "unit": unit.get("unit"),
                    "sequence_length": occurrence.sequence_length,
                    "model": occurrence.run.model,
                    "values": values,
                    "energy": np.cumsum(values**2) / np.sum(values**2)
                    if np.sum(values**2) > 0
                    else np.zeros_like(values),
                    "decay": unit.get("decay", {}),
                }
            )
    return series


def singular_value_depth_profiles(
    occurrences: Sequence[TargetOccurrence], filters: ViewFilters | None = None
) -> list[dict[str, Any]]:
    """Summarize raw spectral endpoints per model, length and layer.

    Keep individual unit/sample values for scatter plots. A truncated spectrum
    supplies a largest value, but cannot supply the matrix's smallest value.
    """
    active = filters or ViewFilters()
    collected: dict[tuple[str, int | None, int], dict[str, list[float]]] = {}
    truncated = False
    for occurrence in occurrences:
        if active.models is not None and occurrence.run.model not in active.models:
            continue
        if (
            occurrence.sequence_length is not None
            and active.sequence_lengths is not None
            and occurrence.sequence_length not in active.sequence_lengths
        ):
            continue
        for layer, unit in iter_units(occurrence, active):
            if unit.get("valid") is False:
                continue
            values = _array_value(unit, "singular_values", occurrence.run.path)
            if (
                values is None
                or values.ndim != 1
                or not values.size
                or not np.all(np.isfinite(values))
                or np.any(values < 0)
            ):
                continue
            key = (occurrence.run.model, occurrence.sequence_length, layer)
            endpoints = collected.setdefault(key, {"largest": [], "smallest": [], "ratio": []})
            endpoints["largest"].append(float(np.max(values)))
            capacity = _rank_capacity(occurrence, unit)
            spectrum = str(unit.get("spectrum", ""))
            if spectrum.startswith("truncated") or (
                capacity is not None and values.size < capacity
            ):
                truncated = True
            elif spectrum == "full" or values.size == capacity:
                smallest = float(np.min(values))
                endpoints["smallest"].append(smallest)
                endpoints["ratio"].append(
                    float(np.max(values)) / smallest if smallest > 0 else float("inf")
                )
    if truncated:
        warnings.warn(
            "smallest singular values are unavailable for truncated spectra; "
            "only full spectra contribute to the smallest-value curve",
            VisualizationWarning,
            stacklevel=2,
        )
    profiles = []
    for (model, length, layer), endpoints in sorted(
        collected.items(), key=lambda item: (item[0][0], item[0][1] or -1, item[0][2])
    ):
        profiles.append(
            {
                "model": model,
                "sequence_length": length,
                "layer": layer,
                **{
                    name: (
                        {
                            **(
                                {"median": float(np.median(values)), "count": len(values)}
                                if name == "ratio"
                                else _distribution(values)
                            ),
                            "values": values,
                        }
                        if values
                        else None
                    )
                    for name, values in endpoints.items()
                },
            }
        )
    return profiles


def spectral_envelopes(
    occurrences: Sequence[TargetOccurrence], filters: ViewFilters | None = None
) -> dict[str, Any] | None:
    """Summarize normalized spectra by early/middle/late depth for one condition."""
    selected = representative_occurrences(occurrences)
    series = spectrum_series(selected, filters)
    if not series:
        return None
    layers = sorted({int(item["layer"]) for item in series})
    layer_position = {layer: index for index, layer in enumerate(layers)}
    phase_names = ("early", "middle", "late")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in series:
        phase_index = min(2, (3 * layer_position[int(item["layer"])]) // max(len(layers), 1))
        grouped[phase_names[phase_index]].append(item)

    envelopes: list[dict[str, Any]] = []
    for phase in phase_names:
        items = grouped.get(phase, [])
        if not items:
            continue
        grid_size = max(len(item["values"]) for item in items)
        grid = np.arange(1, grid_size + 1, dtype=np.float64) / grid_size
        normalized_spectra = []
        energies = []
        alphas = []
        fit_scores = []
        for item in items:
            values = np.asarray(item["values"], dtype=np.float64)
            maximum = values[0] if len(values) and values[0] > 0 else 1.0
            source_grid = np.arange(1, len(values) + 1, dtype=np.float64) / len(values)
            normalized_spectra.append(np.interp(grid, source_grid, values / maximum))
            energies.append(np.interp(grid, source_grid, item["energy"]))
            decay = item.get("decay", {})
            if isinstance(decay.get("alpha"), (int, float)):
                alphas.append(float(decay["alpha"]))
            if isinstance(decay.get("r2"), (int, float)):
                fit_scores.append(float(decay["r2"]))
        spectrum_array = np.asarray(normalized_spectra)
        energy_array = np.asarray(energies)
        envelopes.append(
            {
                "phase": phase,
                "x": grid,
                "spectrum_median": np.median(spectrum_array, axis=0),
                "spectrum_q10": np.quantile(spectrum_array, 0.10, axis=0),
                "spectrum_q90": np.quantile(spectrum_array, 0.90, axis=0),
                "energy_median": np.median(energy_array, axis=0),
                "energy_q10": np.quantile(energy_array, 0.10, axis=0),
                "energy_q90": np.quantile(energy_array, 0.90, axis=0),
                "alpha": float(np.median(alphas)) if alphas else None,
                "decay_r2": float(np.median(fit_scores)) if fit_scores else None,
                "count": len(items),
            }
        )
    return {
        "condition": condition_label(selected),
        "envelopes": envelopes,
        "matrix_count": len(series),
    }


def _summary_mean(layer: dict[str, Any], path: str) -> float | None:
    value = layer.get("layer_summary", {}).get(path)
    return value.get("mean") if isinstance(value, dict) else None


def rank_depth_series(
    occurrences: Sequence[TargetOccurrence], filters: ViewFilters | None = None
) -> dict[str, list[tuple[int, float]]]:
    active = filters or ViewFilters()
    accumulated: dict[str, dict[int, list[float]]] = {
        "effective_rank": defaultdict(list),
        "stable_rank": defaultdict(list),
        "energy_rank_0.95": defaultdict(list),
        "condition_number": defaultdict(list),
    }
    paths = {
        "effective_rank": "rank.effective_entropy",
        "stable_rank": "rank.stable",
        "energy_rank_0.95": "energy_rank.0.95",
        "condition_number": "condition_number",
    }
    for occurrence in occurrences:
        for layer in occurrence.result.get("layers", []):
            index = layer["layer"]
            if active.layers is not None and index not in active.layers:
                continue
            for name, path in paths.items():
                value = _summary_mean(layer, path)
                if isinstance(value, (int, float)) and np.isfinite(value):
                    accumulated[name][index].append(float(value))
    return {
        name: [(layer, float(np.mean(values))) for layer, values in sorted(by_layer.items())]
        for name, by_layer in accumulated.items()
        if by_layer
    }


def rank_depth_profiles(
    occurrences: Sequence[TargetOccurrence], filters: ViewFilters | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Return per-condition depth profiles with head/sample dispersion.

    Rank-like metrics are normalized by the maximum possible matrix rank. Stable rank and
    condition number retain their natural scales.
    """
    active = filters or ViewFilters()
    collected: dict[tuple[str, str, int | None, int], list[float]] = defaultdict(list)
    normalized_names = {"effective_rank", "energy_rank_0.95"}
    for occurrence in occurrences:
        occurrence_has_units = False
        for layer, unit in iter_units(occurrence, active):
            occurrence_has_units = True
            capacity = _rank_capacity(occurrence, unit)
            for name, path in RANK_METRIC_PATHS.items():
                if name in {"decay_alpha", "decay_r2"}:
                    continue
                value = _nested_value(unit, path)
                if value is None:
                    continue
                if name in normalized_names:
                    if capacity is None:
                        continue
                    value /= capacity
                key = (name, occurrence.run.model, occurrence.sequence_length, layer)
                collected[key].append(value)
        # Coarser output granularities retain layer means but not per-unit values.
        if not occurrence_has_units:
            capacity = _rank_capacity(occurrence)
            layers = occurrence.result.get("layers", [])
            for layer in layers:
                index = layer["layer"]
                if active.layers is not None and index not in active.layers:
                    continue
                for name, summary_path in {
                    "effective_rank": "rank.effective_entropy",
                    "stable_rank": "rank.stable",
                    "energy_rank_0.95": "energy_rank.0.95",
                    "condition_number": "condition_number",
                }.items():
                    value = _summary_mean(layer, summary_path)
                    if value is None:
                        continue
                    if name in normalized_names:
                        if capacity is None:
                            continue
                        value /= capacity
                    key = (name, occurrence.run.model, occurrence.sequence_length, index)
                    collected[key].append(value)
            if not layers:
                trends = occurrence.result.get("cross_layer_trends", {})
                trend_groups = {
                    "effective_rank": trends.get("effective_entropy", []),
                    "stable_rank": trends.get("stable_rank", []),
                    "energy_rank_0.95": trends.get("energy_rank", {}).get("0.95", []),
                }
                for name, rows in trend_groups.items():
                    for row in rows:
                        value = row.get("mean") if isinstance(row, dict) else None
                        index = row.get("layer") if isinstance(row, dict) else None
                        if not isinstance(index, int) or not isinstance(value, (int, float)):
                            continue
                        value = float(value)
                        if name in normalized_names:
                            if capacity is None:
                                continue
                            value /= capacity
                        key = (name, occurrence.run.model, occurrence.sequence_length, index)
                        collected[key].append(value)

    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    ordering = lambda item: (  # noqa: E731 - compact deterministic composite key
        item[0][0],
        item[0][1],
        -1 if item[0][2] is None else item[0][2],
        item[0][3],
    )
    for (name, model, length, layer), values in sorted(collected.items(), key=ordering):
        result[name].append(
            {
                "model": model,
                "sequence_length": length,
                "layer": layer,
                **_distribution(values),
            }
        )
    return dict(result)


def rank_length_series(
    occurrences: Sequence[TargetOccurrence], metric: str = "rank.effective_entropy"
) -> list[tuple[int, float]]:
    by_length: dict[int, list[float]] = defaultdict(list)
    for occurrence in occurrences:
        if occurrence.static or occurrence.sequence_length is None:
            continue
        summary = occurrence.result.get("model_summary", {}).get(metric)
        if isinstance(summary, dict) and isinstance(summary.get("mean"), (int, float)):
            by_length[occurrence.sequence_length].append(float(summary["mean"]))
    return [(length, float(np.mean(values))) for length, values in sorted(by_length.items())]


def rank_length_profiles(
    occurrences: Sequence[TargetOccurrence], filters: ViewFilters | None = None
) -> dict[str, list[dict[str, Any]]]:
    """Return normalized rank and stable-rank distributions over sequence length."""
    active = filters or ViewFilters()
    collected: dict[tuple[str, str, int], list[float]] = defaultdict(list)
    paths = {
        "effective_rank_fraction": RANK_METRIC_PATHS["effective_rank"],
        "energy_rank_0.95_fraction": RANK_METRIC_PATHS["energy_rank_0.95"],
        "stable_rank": RANK_METRIC_PATHS["stable_rank"],
    }
    for occurrence in occurrences:
        if occurrence.static or occurrence.sequence_length is None:
            continue
        occurrence_has_values = False
        for _, unit in iter_units(occurrence, active):
            capacity = _rank_capacity(occurrence, unit)
            for name, path in paths.items():
                value = _nested_value(unit, path)
                if value is None:
                    continue
                if name.endswith("_fraction"):
                    if capacity is None:
                        continue
                    value /= capacity
                collected[(name, occurrence.run.model, occurrence.sequence_length)].append(value)
                occurrence_has_values = True
        if occurrence_has_values:
            continue
        capacity = _rank_capacity(occurrence)
        summary_paths = {
            "effective_rank_fraction": "rank.effective_entropy",
            "energy_rank_0.95_fraction": "energy_rank.0.95",
            "stable_rank": "rank.stable",
        }
        for name, summary_path in summary_paths.items():
            summary = occurrence.result.get("model_summary", {}).get(summary_path)
            value = summary.get("mean") if isinstance(summary, dict) else None
            if not isinstance(value, (int, float)) or not np.isfinite(value):
                continue
            value = float(value)
            if name.endswith("_fraction"):
                if capacity is None:
                    continue
                value /= capacity
            collected[(name, occurrence.run.model, occurrence.sequence_length)].append(value)

    result: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (name, model, length), values in sorted(collected.items()):
        result[name].append(
            {
                "model": model,
                "sequence_length": length,
                **_distribution(values),
            }
        )
    return dict(result)


def heatmap_data(
    occurrences: Sequence[TargetOccurrence],
    metric_path: tuple[str, ...] = ("rank", "effective_entropy"),
    filters: ViewFilters | None = None,
    *,
    normalize_rank: bool = False,
) -> dict[str, Any] | None:
    selected = representative_occurrences(occurrences)
    values: dict[tuple[int, int], list[float]] = defaultdict(list)
    for occurrence in selected:
        for layer, unit in iter_units(occurrence, filters):
            unit_index = unit.get("unit")
            if unit_index is None:
                unit_index = 0
            current = _nested_value(unit, metric_path)
            if current is not None:
                if normalize_rank:
                    capacity = _rank_capacity(occurrence, unit)
                    if capacity is None:
                        continue
                    current /= capacity
                values[(layer, unit_index)].append(current)
    if not values:
        return None
    layers = sorted({coordinate[0] for coordinate in values})
    units = sorted({coordinate[1] for coordinate in values})
    matrix = np.full((len(layers), len(units)), np.nan)
    for row, layer in enumerate(layers):
        for column, unit in enumerate(units):
            if (layer, unit) in values:
                matrix[row, column] = np.mean(values[(layer, unit)])
    return {
        "layers": layers,
        "units": units,
        "matrix": matrix,
        "condition": condition_label(selected),
        "sequence_length": selected[0].sequence_length,
        "model": selected[0].run.model,
        "sample_count": len(selected),
    }


def norm_series(
    occurrences: Sequence[TargetOccurrence], filters: ViewFilters | None = None
) -> dict[str, list[tuple[str, float]]]:
    result: dict[str, list[tuple[str, float]]] = {"row": [], "column": []}
    for occurrence in occurrences:
        for layer, unit in iter_units(occurrence, filters):
            label = f"L{layer}/U{unit.get('unit')}"
            for name, key in (("row", "row_norm_stats"), ("column", "col_norm_stats")):
                stats = unit.get(key)
                if isinstance(stats, dict) and isinstance(stats.get("mean"), (int, float)):
                    result[name].append((label, float(stats["mean"])))
    return {name: values for name, values in result.items() if values}


def norm_depth_profiles(
    occurrences: Sequence[TargetOccurrence], filters: ViewFilters | None = None
) -> dict[str, Any] | None:
    """Summarize row/column norm tails and outlier fractions for one condition."""
    selected = representative_occurrences(occurrences)
    active = filters or ViewFilters()
    collected: dict[tuple[str, int], list[float]] = defaultdict(list)
    for occurrence in selected:
        for layer, unit in iter_units(occurrence, active):
            for prefix, key in (("row", "row_norm_stats"), ("column", "col_norm_stats")):
                stats = unit.get(key)
                if not isinstance(stats, dict):
                    continue
                median = stats.get("p50")
                for statistic in ("p50", "p99", "max"):
                    value = stats.get(statistic)
                    if isinstance(value, (int, float)) and np.isfinite(value):
                        collected[(f"{prefix}_{statistic}", layer)].append(float(value))
                if (
                    isinstance(median, (int, float))
                    and median > 0
                    and isinstance(stats.get("p99"), (int, float))
                ):
                    collected[(f"{prefix}_tail_ratio", layer)].append(
                        float(stats["p99"]) / float(median)
                    )
            column_stats = unit.get("col_norm_stats", {})
            shape = unit.get("shape")
            column_count = shape[1] if isinstance(shape, list) and len(shape) == 2 else None
            outliers = column_stats.get("outlier_count") if isinstance(column_stats, dict) else None
            if (
                isinstance(outliers, (int, float))
                and isinstance(column_count, int)
                and column_count > 0
            ):
                collected[("column_outlier_fraction", layer)].append(float(outliers) / column_count)

    if not collected:
        return None
    profiles: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (name, layer), values in sorted(collected.items()):
        profiles[name].append({"layer": layer, **_distribution(values)})
    return {"condition": condition_label(selected), "profiles": dict(profiles)}


def _mean_numeric_curves(curves: Sequence[Any]) -> list[float | None] | None:
    available = [curve for curve in curves if isinstance(curve, list)]
    if not available or len({len(curve) for curve in available}) != 1:
        return None
    averaged: list[float | None] = []
    for index in range(len(available[0])):
        values = [
            float(curve[index])
            for curve in available
            if isinstance(curve[index], (int, float)) and np.isfinite(curve[index])
        ]
        averaged.append(float(np.mean(values)) if values else None)
    return averaged


def _average_curve_section(
    sections: Sequence[dict[str, Any]], curve_names: Sequence[str]
) -> dict[str, Any]:
    if not sections:
        return {}
    result = dict(sections[0])
    for name in curve_names:
        averaged = _mean_numeric_curves([section.get(name) for section in sections])
        if averaged is not None:
            result[name] = averaged
    return result


def inter_layer_data(occurrences: Sequence[TargetOccurrence]) -> dict[str, Any] | None:
    selected = representative_occurrences(occurrences)
    blocks = [
        block
        for occurrence in selected
        if isinstance((block := occurrence.result.get("inter_layer_similarity")), dict)
        and block.get("enabled")
        and "matrix" in block
    ]
    if not blocks:
        return None
    result = dict(blocks[0])
    measure_names = list(
        dict.fromkeys(name for block in blocks for name in block.get("measures", {}))
    )
    averaged_measures: dict[str, dict[str, Any]] = {}
    for name in measure_names:
        measures = [
            block["measures"][name]
            for block in blocks
            if isinstance(block.get("measures", {}).get(name), dict)
            and "matrix" in block["measures"][name]
        ]
        if not measures:
            continue
        averaged = dict(measures[0])
        for key in ("matrix", "distance_matrix", "adjacent_curve"):
            arrays = [
                np.asarray(measure[key], dtype=float) for measure in measures if key in measure
            ]
            if arrays and len({array.shape for array in arrays}) == 1:
                averaged[key] = np.mean(arrays, axis=0).tolist()
        averaged_measures[name] = averaged
    if averaged_measures:
        result["measures"] = averaged_measures
        primary = result.get("measure")
        if primary not in averaged_measures:
            primary = next(iter(averaged_measures))
        result.update(averaged_measures[primary])
    result["selection"] = condition_label(selected)
    result["replicate_count"] = len(blocks)
    return result


def approximation_data(occurrences: Sequence[TargetOccurrence]) -> dict[str, Any] | None:
    selected = representative_occurrences(occurrences)
    blocks = [
        block
        for occurrence in selected
        if isinstance((block := occurrence.result.get("approximation")), dict)
        and block.get("enabled")
    ]
    if not blocks:
        return None
    result = dict(blocks[0])
    result["low_rank"] = _average_curve_section(
        [block.get("low_rank", {}) for block in blocks],
        ("frobenius_error", "spectral_error", "energy_retained"),
    )
    result["quantization"] = _average_curve_section(
        [block.get("quantization", {}) for block in blocks],
        ("frobenius_error", "mse", "sqnr_db"),
    )
    result["combined"] = _average_curve_section(
        [block.get("combined", {}) for block in blocks], ("best_error",)
    )
    functional_sections = [
        block.get("attention_aware", {})
        for block in blocks
        if block.get("attention_aware", {}).get("enabled")
    ]
    if functional_sections:
        functional = dict(functional_sections[0])
        functional["low_rank"] = _average_curve_section(
            [section.get("low_rank", {}) for section in functional_sections],
            ("logit_error", "attention_output_error"),
        )
        functional["quantization"] = _average_curve_section(
            [section.get("quantization", {}) for section in functional_sections],
            ("logit_error", "attention_output_error"),
        )
        result["attention_aware"] = functional
    result["records"] = [record for block in blocks for record in block.get("records", [])]
    result["selection"] = condition_label(selected)
    result["replicate_count"] = len(blocks)
    return result


def cluster_agreement_series(
    runs: Sequence[ResultRun], targets: frozenset[str] | None = None
) -> list[dict[str, Any]]:
    """Return cross-target clustering agreement keyed by model and sequence length."""
    rows: list[dict[str, Any]] = []
    for run in runs:
        samples = {sample["sample_id"]: sample for sample in run.document.get("samples", [])}
        summaries = run.document.get("aggregates", {}).get("analysis_summaries", [])
        for summary in summaries:
            sample = samples.get(summary.get("sample_id"))
            if sample is None:
                continue
            agreements = summary.get("cross_target", {}).get("cluster_label_agreement", {})
            for pair, value in agreements.items():
                pair_targets = frozenset(pair.split("|"))
                if targets is not None and not pair_targets <= targets:
                    continue
                score = value.get("adjusted_rand_index") if isinstance(value, dict) else None
                if isinstance(score, (int, float)) and np.isfinite(score):
                    rows.append(
                        {
                            "model": run.model,
                            "sequence_length": sample["sequence_length"],
                            "pair": pair,
                            "adjusted_rand_index": float(score),
                        }
                    )
    return rows


def target_axes(occurrences: Sequence[TargetOccurrence]) -> tuple[str, str]:
    axes = occurrences[0].result.get("axes", {}) if occurrences else {}
    return str(axes.get("rows", "rows")), str(axes.get("cols", "columns"))
