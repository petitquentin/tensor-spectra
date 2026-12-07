"""JSON-safe conversion and NPZ sidecar extraction."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


class SerializationError(ValueError):
    """Raised when an analysis result cannot be serialized safely."""


_SIDECAR_LIST_KEYS = {"singular_values"}


def _array(value: Any, key: str) -> np.ndarray | None:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value
    if key in _SIDECAR_LIST_KEYS and isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=np.float32)
    return None


def _path_key(parts: tuple[str, ...]) -> str:
    return "/".join(part.replace("/", "_") for part in parts)


def _convert_scalar(value: Any, precision: int | None) -> tuple[Any, bool]:
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, Path):
        return str(value), False
    if isinstance(value, bool) or value is None or isinstance(value, (str, int)):
        return value, False
    if isinstance(value, float):
        if not math.isfinite(value):
            return None, True
        return round(value, precision) if precision is not None else value, False
    return value, False


def serialize_value(
    value: Any,
    *,
    precision: int,
    sidecar_name: str,
    save_sidecar: bool,
    arrays: dict[str, np.ndarray],
    path: tuple[str, ...] = (),
) -> tuple[Any, bool]:
    """Convert a nested result while collecting bulky arrays for an NPZ sidecar."""
    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)

    current_key = path[-1] if path else "value"
    array = _array(value, current_key)
    if array is not None:
        if save_sidecar and array.ndim > 0:
            key = _path_key(path)
            if key in arrays:
                raise SerializationError(f"duplicate NPZ sidecar key: {key}")
            arrays[key] = array
            return f"npz://{sidecar_name}#{key}", bool(not np.isfinite(array).all())
        value = array.tolist()

    if isinstance(value, dict):
        converted: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            child, child_non_finite = serialize_value(
                item,
                precision=precision,
                sidecar_name=sidecar_name,
                save_sidecar=save_sidecar,
                arrays=arrays,
                path=(*path, key),
            )
            output_key = (
                f"{key}_ref" if isinstance(child, str) and child.startswith("npz://") else key
            )
            converted[output_key] = child
            if child_non_finite:
                converted[f"{key}_non_finite"] = True
        # Every non-finite descendant is flagged beside its immediate key, so
        # the flag does not need to cascade through every ancestor object.
        return converted, False
    if isinstance(value, (list, tuple)):
        converted_items: list[Any] = []
        any_non_finite = False
        for index, item in enumerate(value):
            child, child_non_finite = serialize_value(
                item,
                precision=precision,
                sidecar_name=sidecar_name,
                save_sidecar=save_sidecar,
                arrays=arrays,
                path=(*path, str(index)),
            )
            converted_items.append(child)
            any_non_finite |= child_non_finite
        return converted_items, any_non_finite

    scalar_precision = None if path[:2] == ("run", "config") else precision
    converted, non_finite = _convert_scalar(value, scalar_precision)
    if converted is value and not isinstance(value, (bool, type(None), str, int, float)):
        raise SerializationError(
            f"unsupported result value at {_path_key(path)}: {type(value).__name__}"
        )
    return converted, non_finite


def write_json(path: Path, document: dict[str, Any]) -> None:
    path.write_text(
        # Compact: indentation made real runs ~2.7x larger (250 MB for Llama-3.2-1B). Use
        # `python -m json.tool result.json` or `jq .` to read one.
        json.dumps(
            document, allow_nan=False, ensure_ascii=False, separators=(",", ":"), sort_keys=True
        )
        + "\n",
        encoding="utf-8",
    )
