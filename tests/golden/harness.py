"""Normalize, store, and tolerantly compare golden analysis outputs."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

GOLDEN_DIR = Path(__file__).parent / "data"
UPDATE_ENV = "TENSOR_SPECTRA_UPDATE_GOLDEN"

# float32 SVD/BLAS results drift slightly across thread counts, BLAS builds, and
# vectorized rewrites; anything beyond these bounds is a behavioral change.
REL_TOL = 1e-4
ABS_TOL = 1e-6
# Condition numbers amplify float32 SVD error on the smallest singular value by kappa:
# for kappa ~ 1e5 (e.g. causal attention maps) the ratio is only reproducible to ~eps*kappa
# across LAPACK/BLAS builds, so these paths get a looser relative tolerance.
LOOSE_REL_TOL = 1e-2
LOOSE_PATH_MARKERS = ("condition_number",)
MAX_REPORTED = 25


def normalize(value: Any) -> Any:
    """Convert analysis results to plain JSON values (non-finite floats as strings)."""
    if isinstance(value, torch.Tensor):
        return normalize(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return normalize(value.tolist())
    if isinstance(value, np.generic):
        return normalize(value.item())
    if isinstance(value, Mapping):
        return {str(key): normalize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalize(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    return value


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def diff(expected: Any, actual: Any, path: str = "$") -> list[str]:
    """Return human-readable mismatches between two normalized documents."""
    mismatches: list[str] = []

    def visit(left: Any, right: Any, where: str) -> None:
        if len(mismatches) >= MAX_REPORTED:
            return
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(set(left) | set(right)):
                if key not in right:
                    mismatches.append(f"{where}.{key}: missing in actual")
                elif key not in left:
                    mismatches.append(f"{where}.{key}: unexpected in actual")
                else:
                    visit(left[key], right[key], f"{where}.{key}")
            return
        if isinstance(left, list) and isinstance(right, list):
            if len(left) != len(right):
                mismatches.append(f"{where}: length {len(left)} != {len(right)}")
                return
            for index, (first, second) in enumerate(zip(left, right, strict=True)):
                visit(first, second, f"{where}[{index}]")
            return
        if _is_number(left) and _is_number(right):
            if isinstance(left, int) and isinstance(right, int):
                if left != right:
                    mismatches.append(f"{where}: {left} != {right}")
            elif not math.isclose(
                left,
                right,
                rel_tol=LOOSE_REL_TOL
                if any(marker in where for marker in LOOSE_PATH_MARKERS)
                else REL_TOL,
                abs_tol=ABS_TOL,
            ):
                mismatches.append(f"{where}: {left!r} != {right!r}")
            return
        if left != right:
            mismatches.append(f"{where}: {left!r} != {right!r}")

    visit(expected, actual, path)
    return mismatches


def check_golden(name: str, actual: Any) -> None:
    """Compare ``actual`` with ``data/<name>.json``; rewrite it when updating is requested."""
    path = GOLDEN_DIR / f"{name}.json"
    normalized = normalize(actual)
    if os.environ.get(UPDATE_ENV) == "1":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(normalized, indent=1, sort_keys=True) + "\n")
        return
    if not path.is_file():
        raise AssertionError(f"missing golden file {path}; run with {UPDATE_ENV}=1 to create it")
    expected = json.loads(path.read_text())
    mismatches = diff(expected, normalized)
    if mismatches:
        details = "\n  ".join(mismatches)
        raise AssertionError(
            f"golden output '{name}' changed ({len(mismatches)} shown, "
            f"rel_tol={REL_TOL}, abs_tol={ABS_TOL}):\n  {details}\n"
            f"If the change is intended, regenerate with {UPDATE_ENV}=1 and review the diff."
        )
