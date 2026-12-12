"""Per-sample checkpoints that let an interrupted run resume without recomputing samples.

Each analyzed sample is saved atomically to ``<output.dir>/<run_name>/.checkpoints/`` together
with the configuration hash. A resumed run reuses only checkpoints written under the same
hash, loads them with ``torch.load(weights_only=True)`` (no arbitrary code execution), and the
directory is removed once the final result document has been written.
"""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tensor_spectra.config import TensorSpectraConfig, config_hash
from tensor_spectra.logging import result_path

# Bump whenever the analysis payload changes meaning, so a resumed run recomputes samples
# instead of mixing old and new results. 2: whitened low-rank curves moved to a whitening block.
# 3: schema 3.0.0 field names (centered_spectrum, rope_comparison paths, whitening.enabled, ...).
CHECKPOINT_FORMAT = 3


@dataclass(frozen=True, slots=True)
class SampleCheckpoint:
    """Everything the pipeline needs to restore one analyzed sample."""

    sample_id: int | None
    analysis: dict[str, Any]
    matrix_count: int
    failures: list[dict[str, Any]]
    captured_targets: list[str]


def _safe(value: Any) -> Any:
    """Convert NumPy values so the payload loads under ``weights_only=True``."""
    if isinstance(value, np.ndarray):
        return torch.from_numpy(value.copy())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {key: _safe(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_safe(item) for item in value)
    if isinstance(value, list):
        return [_safe(item) for item in value]
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    return value


class CheckpointStore:
    """Read and write per-sample checkpoints for one configuration."""

    def __init__(self, config: TensorSpectraConfig) -> None:
        self.directory = result_path(config).parent / ".checkpoints"
        self.config_hash = config_hash(config)

    def _path(self, sample_id: int | None) -> Path:
        name = "model-level" if sample_id is None else f"sample-{sample_id:06d}"
        return self.directory / f"{name}.pt"

    def save(self, checkpoint: SampleCheckpoint) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self._path(checkpoint.sample_id)
        temporary = path.with_name(f".{path.name}.tmp")
        torch.save(
            {
                "format": CHECKPOINT_FORMAT,
                "config_hash": self.config_hash,
                "sample_id": checkpoint.sample_id,
                "analysis": _safe(checkpoint.analysis),
                "matrix_count": checkpoint.matrix_count,
                "failures": _safe(checkpoint.failures),
                "captured_targets": list(checkpoint.captured_targets),
            },
            temporary,
        )
        os.replace(temporary, path)

    def load(self, sample_id: int | None) -> SampleCheckpoint | None:
        """Return a valid checkpoint for this configuration, or ``None``."""
        path = self._path(sample_id)
        if not path.is_file():
            return None
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:  # A corrupt or incompatible checkpoint is recomputed.
            print(f"Ignoring unreadable checkpoint {path}: {exc}", file=sys.stderr)
            return None
        if (
            not isinstance(payload, dict)
            or payload.get("format") != CHECKPOINT_FORMAT
            or payload.get("config_hash") != self.config_hash
            or payload.get("sample_id") != sample_id
        ):
            print(f"Ignoring checkpoint from a different configuration: {path}", file=sys.stderr)
            return None
        return SampleCheckpoint(
            sample_id=sample_id,
            analysis=payload["analysis"],
            matrix_count=int(payload["matrix_count"]),
            failures=list(payload["failures"]),
            captured_targets=list(payload["captured_targets"]),
        )

    def clear(self) -> None:
        shutil.rmtree(self.directory, ignore_errors=True)
