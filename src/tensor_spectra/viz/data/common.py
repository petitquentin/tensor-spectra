"""Condition grouping, representative occurrences, and distribution helpers."""

from __future__ import annotations

import warnings
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from tensor_spectra.logging import ResultValidationError, resolve_array
from tensor_spectra.viz.data.results import TargetOccurrence, VisualizationWarning


def nested_value(value: Any, path: tuple[str, ...]) -> float | None:
    current = value
    for key in path:
        current = current.get(key) if isinstance(current, dict) else None
    if isinstance(current, (int, float)) and np.isfinite(current):
        return float(current)
    return None


def rank_capacity(occurrence: TargetOccurrence, unit: dict[str, Any] | None = None) -> int | None:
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


def run_aggregate(occurrences: Sequence[TargetOccurrence]) -> dict[str, Any] | None:
    """The run-level aggregate covering exactly these occurrences, when the run wrote one.

    Occurrences selected by :func:`representative_occurrences` share a model and length; the
    run's ``aggregates.by_sequence_length`` entry matches them when they all come from one
    result file and no sample was filtered out.
    """
    if not occurrences:
        return None
    first = occurrences[0]
    if first.static or first.sequence_length is None:
        return None
    if any(item.run is not first.run or item.target != first.target for item in occurrences):
        return None
    group = (
        first.run.document.get("aggregates", {})
        .get("by_sequence_length", {})
        .get(str(first.sequence_length), {})
    )
    aggregate = group.get("per_target", {}).get(first.target)
    if not isinstance(aggregate, dict) or aggregate.get("sample_count") != len(occurrences):
        return None
    return aggregate


def condition_label(occurrences: Sequence[TargetOccurrence]) -> str:
    """Return a concise label for a condition selected by ``representative_occurrences``."""
    if not occurrences:
        return "no condition"
    model, length = _condition_key(occurrences[0])
    length_label = "static" if length is None else f"S={length:g}"
    replicate_label = f", n={len(occurrences)}" if len(occurrences) > 1 else ""
    return f"{model}, {length_label}{replicate_label}"


def distribution_summary(values: Sequence[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(array)),
        "median": float(np.median(array)),
        "q10": float(np.quantile(array, 0.10)),
        "q90": float(np.quantile(array, 0.90)),
        "count": len(array),
    }


def array_value(unit: dict[str, Any], key: str, result_path: Path) -> np.ndarray | None:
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
