"""Singular-value spectra series, depth profiles, and spectral envelopes."""

from __future__ import annotations

import warnings
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from tensor_spectra.viz.data.common import (
    array_value,
    condition_label,
    distribution_summary,
    rank_capacity,
    representative_occurrences,
)
from tensor_spectra.viz.data.results import (
    TargetOccurrence,
    ViewFilters,
    VisualizationWarning,
    iter_units,
)


def spectrum_series(
    occurrences: Sequence[TargetOccurrence],
    filters: ViewFilters | None = None,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Singular values and cumulative energy of each unit, in occurrence order.

    ``limit`` stops after that many spectra, so sidecar arrays past it are never read.
    """
    series: list[dict[str, Any]] = []
    for occurrence in occurrences:
        for layer, unit in iter_units(occurrence, filters):
            if limit is not None and len(series) >= limit:
                return series
            values = array_value(unit, "singular_values", occurrence.run.path)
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


def singular_values_depth_profiles(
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
            values = array_value(unit, "singular_values", occurrence.run.path)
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
            capacity = rank_capacity(occurrence, unit)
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
                                else distribution_summary(values)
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
