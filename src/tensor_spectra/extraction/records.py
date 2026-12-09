"""Target-independent matrix containers and their construction invariants."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypedDict

import torch

RowAxis = Literal["tokens", "query_tokens", "out_dim"]
ColumnAxis = Literal["channels", "key_tokens", "in_dim"]
_ROW_AXES = {"tokens", "query_tokens", "out_dim"}
_COLUMN_AXES = {"channels", "key_tokens", "in_dim"}


class AxisSemantics(TypedDict):
    rows: RowAxis
    cols: ColumnAxis


class RecordFlags(TypedDict):
    rope_applied: bool | None
    hook_point: str | None


class BundleMetadata(TypedDict):
    n_layers: int
    n_units: int
    R: int
    C: int
    runtime_dtype: str
    kernel_forced: bool


class RecordValidationError(ValueError):
    """Raised when a normalized extraction record violates §9 invariants."""


@dataclass(frozen=True, slots=True)
class MatrixRecord:
    target: str
    layer: int
    unit: int | None
    matrix: torch.Tensor
    axes: AxisSemantics
    flags: RecordFlags

    def __post_init__(self) -> None:
        if not isinstance(self.target, str) or not self.target:
            raise RecordValidationError("MatrixRecord.target must not be empty")
        if isinstance(self.layer, bool) or not isinstance(self.layer, int) or self.layer < 0:
            raise RecordValidationError("MatrixRecord.layer must be a non-negative integer")
        if self.unit is not None and (
            isinstance(self.unit, bool) or not isinstance(self.unit, int) or self.unit < 0
        ):
            raise RecordValidationError("MatrixRecord.unit must be None or a non-negative integer")
        if not isinstance(self.matrix, torch.Tensor) or self.matrix.ndim != 2:
            raise RecordValidationError(
                "MatrixRecord.matrix must be a two-dimensional torch.Tensor"
            )
        if self.matrix.dtype != torch.float32:
            raise RecordValidationError("MatrixRecord.matrix must use analysis dtype float32")
        if self.matrix.requires_grad:
            raise RecordValidationError("MatrixRecord.matrix must be detached from autograd")
        if not bool(torch.isfinite(self.matrix).all()):
            raise RecordValidationError("MatrixRecord.matrix contains NaN or Inf")
        if not isinstance(self.axes, dict) or set(self.axes) != {"rows", "cols"}:
            raise RecordValidationError("MatrixRecord.axes must define non-empty rows and cols")
        if not all(self.axes.values()):
            raise RecordValidationError("MatrixRecord.axes must define non-empty rows and cols")
        if self.axes["rows"] not in _ROW_AXES or self.axes["cols"] not in _COLUMN_AXES:
            raise RecordValidationError("MatrixRecord.axes contains an unknown axis semantic")
        if not isinstance(self.flags, dict) or set(self.flags) != {"rope_applied", "hook_point"}:
            raise RecordValidationError(
                "MatrixRecord.flags must define rope_applied and hook_point"
            )
        if self.flags["rope_applied"] is not None and not isinstance(
            self.flags["rope_applied"], bool
        ):
            raise RecordValidationError("MatrixRecord.flags.rope_applied must be bool or None")
        if self.flags["hook_point"] is not None and not isinstance(self.flags["hook_point"], str):
            raise RecordValidationError("MatrixRecord.flags.hook_point must be str or None")

        object.__setattr__(self, "axes", dict(self.axes))
        object.__setattr__(self, "flags", dict(self.flags))


@dataclass(frozen=True, slots=True)
class TargetBundle:
    target: str
    static: bool
    records: list[MatrixRecord]
    meta: BundleMetadata
    # Optional whitening calibration inputs keyed by record (layer, unit): one sample per row,
    # one column per matrix column (e.g. projection inputs for weight targets).
    calibration: dict[tuple[int, int | None], torch.Tensor] | None = None
    # Optional additive offsets keyed by record (layer, unit): one value per matrix column,
    # added to every row by the model (e.g. the k_proj bias of each key head).
    offsets: dict[tuple[int, int | None], torch.Tensor] | None = None
    # Optional per-layer RoPE of pre-RoPE records: maps a [tokens, channels] matrix of that
    # layer to the matrix the model attends with (any dtype and device).
    rotations: dict[int, Callable[[torch.Tensor], torch.Tensor]] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.records, (list, tuple)):
            raise RecordValidationError("TargetBundle.records must be a list or tuple")
        records = list(self.records)
        if not isinstance(self.target, str) or not self.target:
            raise RecordValidationError("TargetBundle.target must not be empty")
        if not isinstance(self.static, bool):
            raise RecordValidationError("TargetBundle.static must be a bool")
        if not records:
            raise RecordValidationError("TargetBundle.records must not be empty")
        if any(not isinstance(record, MatrixRecord) for record in records):
            raise RecordValidationError("TargetBundle.records must contain MatrixRecord objects")
        if any(record.target != self.target for record in records):
            raise RecordValidationError("all records in a bundle must have the bundle target")

        required_meta = {"n_layers", "n_units", "R", "C", "runtime_dtype", "kernel_forced"}
        if not isinstance(self.meta, dict) or set(self.meta) != required_meta:
            raise RecordValidationError(
                f"TargetBundle.meta must define exactly: {', '.join(sorted(required_meta))}"
            )
        for name in ("n_layers", "n_units", "R", "C"):
            value = self.meta[name]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise RecordValidationError(f"TargetBundle.meta.{name} must be a positive integer")
        if not isinstance(self.meta["runtime_dtype"], str) or not self.meta["runtime_dtype"]:
            raise RecordValidationError("TargetBundle.meta.runtime_dtype must not be empty")
        if not isinstance(self.meta["kernel_forced"], bool):
            raise RecordValidationError("TargetBundle.meta.kernel_forced must be a bool")
        coordinates = [(record.layer, record.unit) for record in records]
        if len(coordinates) != len(set(coordinates)):
            raise RecordValidationError(
                "TargetBundle records must have unique layer/unit coordinates"
            )

        if self.offsets is not None:
            shapes = {(record.layer, record.unit): record.matrix.shape for record in records}
            for coordinate, offset in self.offsets.items():
                if coordinate not in shapes:
                    raise RecordValidationError(f"offset {coordinate} has no matching record")
                if (
                    not isinstance(offset, torch.Tensor)
                    or offset.ndim != 1
                    or offset.shape[0] != shapes[coordinate][1]
                ):
                    raise RecordValidationError(
                        f"offset {coordinate} must be a vector with one value per matrix column"
                    )
        if self.rotations is not None:
            layers = {record.layer for record in records}
            if set(self.rotations) != layers or not all(map(callable, self.rotations.values())):
                raise RecordValidationError(
                    "TargetBundle.rotations must hold one callable per record layer"
                )
        if not self.static:
            expected_shape = (self.meta["R"], self.meta["C"])
            if any(tuple(record.matrix.shape) != expected_shape for record in records):
                raise RecordValidationError(
                    "activation records must share the shape declared by meta.R/meta.C"
                )
            if len({(record.axes["rows"], record.axes["cols"]) for record in records}) != 1:
                raise RecordValidationError("activation records must share axis semantics")

        if self.calibration is not None:
            by_coordinate = {(record.layer, record.unit): record for record in records}
            for coordinate, inputs in self.calibration.items():
                record = by_coordinate.get(coordinate)
                if record is None:
                    raise RecordValidationError(
                        f"TargetBundle.calibration has no record at {coordinate}"
                    )
                if (
                    not isinstance(inputs, torch.Tensor)
                    or inputs.ndim != 2
                    or inputs.shape[1] != record.matrix.shape[1]
                ):
                    raise RecordValidationError(
                        "TargetBundle.calibration inputs must be [samples, matrix columns]"
                    )

        object.__setattr__(self, "records", records)
        object.__setattr__(self, "meta", dict(self.meta))
