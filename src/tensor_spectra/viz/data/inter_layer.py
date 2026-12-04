"""Inter-layer similarity data and cross-target cluster agreement."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from tensor_spectra.viz.data.common import (
    condition_label,
    representative_occurrences,
    run_aggregate,
)
from tensor_spectra.viz.data.results import ResultRun, TargetOccurrence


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
    # Clusters of one sample are not the clusters of the mean matrix: use the run-level
    # clustering (recomputed on the mean similarity matrix) when the run wrote it.
    aggregate = run_aggregate(selected)
    clustering = (aggregate or {}).get("inter_layer_similarity", {}).get("clustering")
    if isinstance(clustering, dict) and clustering.get("enabled"):
        result["clustering"] = clustering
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
