"""Pre- vs post-RoPE spectra of the same captured keys or queries (analysis.rope_comparison)."""

from __future__ import annotations

import dataclasses
import math
from collections import defaultdict
from collections.abc import Iterator
from typing import Any

import numpy as np
import torch

from tensor_spectra.config import TensorSpectraConfig
from tensor_spectra.extraction import MatrixRecord, TargetBundle
from tensor_spectra.spectral import SpectralOptions, analyze_matrices

from .compose import compose_bundle

ROPE_TARGETS = ("kv_cache.K", "queries.Q")


def rotated_bundle(bundle: TargetBundle) -> TargetBundle:
    """The post-RoPE copy of a pre-RoPE bundle: each record rotated by its layer's RoPE."""
    if bundle.rotations is None:
        raise ValueError(f"{bundle.target} carries no RoPE rotations")
    records = [
        dataclasses.replace(
            record,
            matrix=bundle.rotations[record.layer](record.matrix),
            flags={**record.flags, "rope_applied": True},
        )
        for record in bundle.records
    ]
    return dataclasses.replace(bundle, records=records, rotations=None, offsets=None)


def _ordered(bundle: TargetBundle) -> list[MatrixRecord]:
    return sorted(
        bundle.records, key=lambda item: (item.layer, -1 if item.unit is None else item.unit)
    )


def _compact(metrics: dict[str, Any]) -> dict[str, Any]:
    """The compared subset of the spectral metrics, under the same paths (``rank.stable``)."""
    if not metrics.get("valid"):
        return {"valid": False, "issues": list(metrics.get("issues", []))}
    compact: dict[str, Any] = {
        "norms": {
            "spectral": metrics["norms"]["spectral"],
            "frobenius": metrics["norms"]["frobenius"],
        },
        "rank": {
            "stable": metrics["rank"]["stable"],
            "effective_entropy": metrics["rank"]["effective_entropy"],
        },
        "energy_rank": dict(metrics["energy_rank"]),
        "condition_number": metrics["condition_number"],
    }
    if "sigma_ratios" in metrics:
        compact["sigma_ratios"] = dict(metrics["sigma_ratios"])
    return compact


def _relative_change(before: list[float], after: list[float]) -> float | None:
    if not before or len(before) != len(after):
        return None
    first = np.asarray(before, dtype=np.float64)
    second = np.asarray(after, dtype=np.float64)
    norm = float(np.linalg.norm(first))
    return float(np.linalg.norm(second - first) / norm) if norm > 0 else None


def _scalars(block: dict[str, Any], prefix: str = "") -> Iterator[tuple[str, float]]:
    """Finite scalars of a nested block, keyed by dotted path (``energy_rank.0.9``)."""
    for key, value in block.items():
        if isinstance(value, dict):
            yield from _scalars(value, f"{prefix}{key}.")
        elif (
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        ):
            yield f"{prefix}{key}", float(value)


def _mean_metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean of each finite scalar, keyed by dotted metric path, over valid records."""
    values: dict[str, list[float]] = defaultdict(list)
    for item in items:
        if not item.get("valid", True):
            continue
        for path, number in _scalars(item):
            values[path].append(number)
    return {path: float(np.mean(numbers)) for path, numbers in sorted(values.items())}


def compare_rope(
    bundle: TargetBundle, config: TensorSpectraConfig, options: SpectralOptions
) -> dict[str, Any]:
    """Spectra of a pre-RoPE capture and of the same matrices once rotated by the model's RoPE.

    Both sides are composed like the target (``analysis.compose``) and analyzed by the same
    fp32 engine, so the differences come from RoPE alone. RoPE rotates each token row, so
    Frobenius norms match; the spectrum, stable and effective ranks generally do not.
    """
    if any(record.flags.get("rope_applied") is not False for record in bundle.records):
        return {"enabled": False, "reason": f"{bundle.target} was captured after RoPE"}
    if bundle.rotations is None:
        return {"enabled": False, "reason": "the capture recorded no RoPE (model without rotary)"}
    mode, group_size = config.analysis.compose, config.analysis.layer_group_size
    pre, composition = compose_bundle(bundle, mode, group_size)
    post, _ = compose_bundle(rotated_bundle(bundle), mode, group_size)
    pre_records, post_records = _ordered(pre), _ordered(post)
    spectral = dataclasses.replace(
        options,
        compute_singular_vectors=False,
        per_row_norms=False,
        per_col_norms=False,
        per_row_value_stats=False,
        per_col_value_stats=False,
    )
    pre_metrics = analyze_matrices([record.matrix for record in pre_records], spectral)
    post_metrics = analyze_matrices([record.matrix for record in post_records], spectral)
    records: list[dict[str, Any]] = []
    for record, before, after in zip(pre_records, pre_metrics, post_metrics, strict=True):
        records.append(
            {
                "layer": record.layer,
                "unit": record.unit,
                "pre": _compact(dict(before)),
                "post": _compact(dict(after)),
                "spectrum_relative_change": _relative_change(
                    before.get("singular_values", []), after.get("singular_values", [])
                ),
            }
        )
    changes = [item["spectrum_relative_change"] for item in records]
    finite = [value for value in changes if value is not None]
    return {
        "enabled": True,
        **({"composition": composition} if composition is not None else {}),
        "summary": {
            "pre": _mean_metrics([item["pre"] for item in records]),
            "post": _mean_metrics([item["post"] for item in records]),
            "spectrum_relative_change": {
                "mean": float(np.mean(finite)) if finite else None,
                "max": float(np.max(finite)) if finite else None,
            },
        },
        "records": records,
    }


def rope_comparison_for(
    bundle: TargetBundle, config: TensorSpectraConfig, options: SpectralOptions
) -> dict[str, Any] | None:
    """The ``rope_comparison`` block of a target, or ``None`` when it does not apply."""
    if not config.analysis.rope_comparison or bundle.target not in ROPE_TARGETS:
        return None
    with torch.no_grad():
        return compare_rope(bundle, config, options)
