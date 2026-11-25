"""Result loading, filtering, and target-occurrence selection."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tensor_spectra.logging import ResultValidationError, read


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


def target_axes(occurrences: Sequence[TargetOccurrence]) -> tuple[str, str]:
    axes = occurrences[0].result.get("axes", {}) if occurrences else {}
    return str(axes.get("rows", "rows")), str(axes.get("cols", "columns"))
