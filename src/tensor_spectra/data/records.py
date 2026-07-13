"""Normalized benchmark sample records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


class SampleValidationError(ValueError):
    """Raised when a benchmark adapter emits an invalid sample."""


@dataclass(frozen=True, slots=True)
class BenchmarkSample:
    input_ids: torch.Tensor
    target_length: int
    actual_length: int
    task: str
    source_index: int
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.input_ids, torch.Tensor) or self.input_ids.ndim != 2:
            raise SampleValidationError("input_ids must be a two-dimensional torch.Tensor")
        if self.input_ids.shape[0] != 1:
            raise SampleValidationError("input_ids must contain exactly one sample")
        if self.input_ids.dtype != torch.int64:
            raise SampleValidationError("input_ids must use torch.int64")
        if bool((self.input_ids < 0).any()):
            raise SampleValidationError("input_ids must not contain negative token IDs")
        if not isinstance(self.target_length, int) or self.target_length <= 0:
            raise SampleValidationError("target_length must be a positive integer")
        if self.actual_length != self.input_ids.shape[-1] or self.actual_length <= 0:
            raise SampleValidationError("actual_length must match input_ids.shape[-1]")
        if not self.task:
            raise SampleValidationError("task must not be empty")
        if not isinstance(self.source_index, int) or self.source_index < 0:
            raise SampleValidationError("source_index must be a non-negative integer")
        if not isinstance(self.metadata, dict):
            raise SampleValidationError("metadata must be a dictionary")
        object.__setattr__(self, "metadata", dict(self.metadata))
