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


def heatmap_data(
    occurrences: Sequence[TargetOccurrence],
    metric_path: tuple[str, ...] = ("rank", "effective_entropy"),
    filters: ViewFilters | None = None,
) -> dict[str, Any] | None:
    values: dict[tuple[int, int], list[float]] = defaultdict(list)
    for occurrence in occurrences:
        for layer, unit in iter_units(occurrence, filters):
            unit_index = unit.get("unit")
            if unit_index is None:
                unit_index = 0
            current: Any = unit
            for key in metric_path:
                current = current.get(key) if isinstance(current, dict) else None
            if isinstance(current, (int, float)) and np.isfinite(current):
                values[(layer, unit_index)].append(float(current))
    if not values:
        return None
    layers = sorted({coordinate[0] for coordinate in values})
    units = sorted({coordinate[1] for coordinate in values})
    matrix = np.full((len(layers), len(units)), np.nan)
    for row, layer in enumerate(layers):
        for column, unit in enumerate(units):
            if (layer, unit) in values:
                matrix[row, column] = np.mean(values[(layer, unit)])
    return {"layers": layers, "units": units, "matrix": matrix}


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


def inter_layer_data(occurrences: Sequence[TargetOccurrence]) -> dict[str, Any] | None:
    for occurrence in occurrences:
        block = occurrence.result.get("inter_layer_similarity")
        if isinstance(block, dict) and block.get("enabled") and "matrix" in block:
            return block
    return None


def approximation_data(occurrences: Sequence[TargetOccurrence]) -> dict[str, Any] | None:
    for occurrence in occurrences:
        block = occurrence.result.get("approximation")
        if isinstance(block, dict) and block.get("enabled"):
            return block
    return None


def target_axes(occurrences: Sequence[TargetOccurrence]) -> tuple[str, str]:
    axes = occurrences[0].result.get("axes", {}) if occurrences else {}
    return str(axes.get("rows", "rows")), str(axes.get("cols", "columns"))
