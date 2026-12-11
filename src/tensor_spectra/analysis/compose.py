"""Whole-layer and layer-group matrices assembled from per-head records (``analysis.compose``).

Extraction yields one ``[tokens, d_head]`` matrix per head. ``compose: layer`` concatenates the
heads of each layer along the channels (``[tokens, units * d_head]``); ``compose: layer_group``
also concatenates ``layer_group_size`` consecutive layers (``[tokens, G * units * d_head]``).
Columns are ordered layer by layer, then head by head. Only targets whose rows are tokens are
composed: other targets keep their per-head records and report why.
"""

from __future__ import annotations

import dataclasses
from collections import defaultdict
from typing import Any

import torch

from tensor_spectra.extraction import MatrixRecord, TargetBundle


class CompositionError(ValueError):
    """Raised when a bundle cannot be composed as requested."""


def composition_skip_reason(bundle: TargetBundle) -> str | None:
    """Why ``bundle`` keeps its per-head records under ``compose != head``, if it does."""
    if bundle.static:
        return "static weights are not composed (see targets.weights.per_head_split)"
    rows = bundle.records[0].axes["rows"]
    if rows != "tokens":
        return f"rows are {rows}, not tokens: units do not share a token axis"
    return None


def compose_bundle(
    bundle: TargetBundle, mode: str, group_size: int = 1
) -> tuple[TargetBundle, dict[str, Any] | None]:
    """Compose ``bundle`` and describe the result, or return it unchanged for ``mode='head'``.

    The description (``None`` for ``head``) lists the source layers of each composed record,
    whose ``layer`` is the group index, and the trailing layers left out when the layer count
    is not a multiple of ``group_size``: every composed matrix keeps one shape.
    """
    if mode == "head":
        return bundle, None
    if mode not in {"layer", "layer_group"}:
        raise CompositionError(f"unknown composition '{mode}'")
    reason = composition_skip_reason(bundle)
    if reason is not None:
        return bundle, {"mode": "head", "requested": mode, "reason": reason}

    size = 1 if mode == "layer" else int(group_size)
    by_layer: dict[int, list[MatrixRecord]] = defaultdict(list)
    for record in bundle.records:
        by_layer[record.layer].append(record)
    layers = sorted(by_layer)
    units = {len(records) for records in by_layer.values()}
    if len(units) != 1:
        raise CompositionError("every layer must hold the same number of units to be composed")
    group_count = len(layers) // size
    if group_count == 0:
        raise CompositionError(
            f"analysis.layer_group_size ({size}) exceeds the {len(layers)} layers of the target"
        )
    groups = [layers[index * size : (index + 1) * size] for index in range(group_count)]
    first = bundle.records[0]
    records = []
    offsets: dict[tuple[int, int | None], torch.Tensor] | None = (
        {} if bundle.offsets is not None else None
    )
    for index, group in enumerate(groups):
        members = [
            record
            for layer in group
            for record in sorted(by_layer[layer], key=lambda item: item.unit or 0)
        ]
        parts = [record.matrix for record in members]
        matrix = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        if offsets is not None and bundle.offsets is not None:
            offsets[(index, None)] = torch.cat(
                [bundle.offsets[(record.layer, record.unit)] for record in members]
            )
        records.append(
            MatrixRecord(
                target=bundle.target,
                layer=index,
                unit=None,
                matrix=matrix.contiguous(),
                axes=dict(first.axes),
                flags=dict(first.flags),
            )
        )
    meta = {
        **bundle.meta,
        "n_layers": group_count,
        "n_units": 1,
        "C": int(records[0].matrix.shape[1]),
    }
    description = {
        "mode": mode,
        "group_size": size,
        "units_per_layer": units.pop(),
        "groups": groups,
        "dropped_layers": layers[group_count * size :],
    }
    composed = dataclasses.replace(
        bundle,
        records=records,
        meta=meta,
        calibration=None,
        offsets=offsets,
        rotations=None,
        attention=None,
    )
    return composed, description
