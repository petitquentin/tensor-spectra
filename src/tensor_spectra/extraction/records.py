"""Target-independent matrix containers and their construction invariants."""

from __future__ import annotations

import math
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


class _RequiredRecordFlags(TypedDict):
    rope_applied: bool | None
    hook_point: str | None


class RecordFlags(_RequiredRecordFlags, total=False):
    """Capture flags of a record; ``None`` means unknown or not applicable.

    ``qk_norm_applied`` tells whether the model's normalization of the query/key projection
    (Qwen3 ``q_norm``/``k_norm``) was applied; ``None`` (the default when a plugin leaves it
    out) for targets and models without one.
    """

    qk_norm_applied: bool | None


class BundleMetadata(TypedDict):
    n_layers: int
    n_units: int
    R: int
    C: int
    runtime_dtype: str
    kernel_forced: bool


_REQUIRED_FLAGS = {"rope_applied", "hook_point"}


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
        if not isinstance(self.flags, dict) or not (
            _REQUIRED_FLAGS <= set(self.flags) <= _REQUIRED_FLAGS | {"qk_norm_applied"}
        ):
            raise RecordValidationError(
                "MatrixRecord.flags must define rope_applied and hook_point "
                "(and optionally qk_norm_applied)"
            )
        flags = {"qk_norm_applied": None, **self.flags}
        for name in ("rope_applied", "qk_norm_applied"):
            if flags[name] is not None and not isinstance(flags[name], bool):
                raise RecordValidationError(f"MatrixRecord.flags.{name} must be bool or None")
        if flags["hook_point"] is not None and not isinstance(flags["hook_point"], str):
            raise RecordValidationError("MatrixRecord.flags.hook_point must be str or None")

        object.__setattr__(self, "axes", dict(self.axes))
        object.__setattr__(self, "flags", flags)


@dataclass(frozen=True, slots=True)
class AttentionSpec:
    """How one layer turns queries and keys into attention probabilities.

    Logits are ``scaling * q k^T`` (``None``: ``1 / sqrt(d_head)``), soft-capped to
    ``softcap * tanh(logits / softcap)`` when ``softcap`` is set, then causally masked; with
    ``sliding_window = W``, query ``i`` only sees keys ``j`` with ``i - W < j <= i`` (the Hugging
    Face convention). ``unsupported`` names an attention feature that this model does not
    capture (attention sinks, bidirectional or chunked attention): analyses that recompute
    attention (attention outputs, value whitening) are skipped with a reason instead of
    reporting a different attention.
    """

    scaling: float | None = None
    sliding_window: int | None = None
    softcap: float | None = None
    unsupported: str | None = None

    def __post_init__(self) -> None:
        if self.scaling is not None and not (
            isinstance(self.scaling, (int, float))
            and math.isfinite(self.scaling)
            and self.scaling > 0
        ):
            raise RecordValidationError("AttentionSpec.scaling must be a positive finite number")
        if self.sliding_window is not None and (
            isinstance(self.sliding_window, bool)
            or not isinstance(self.sliding_window, int)
            or self.sliding_window <= 0
        ):
            raise RecordValidationError("AttentionSpec.sliding_window must be a positive integer")
        if self.softcap is not None and not (
            isinstance(self.softcap, (int, float))
            and math.isfinite(self.softcap)
            and self.softcap > 0
        ):
            raise RecordValidationError("AttentionSpec.softcap must be a positive finite number")

    def scale(self, d_head: int) -> float:
        """The factor applied to ``q k^T``."""
        return float(self.scaling) if self.scaling is not None else 1 / math.sqrt(d_head)

    def is_default(self, d_head: int) -> bool:
        """Plain causal softmax attention with ``1 / sqrt(d_head)`` scaling."""
        return (
            self.sliding_window is None
            and self.softcap is None
            and self.unsupported is None
            and (self.scaling is None or math.isclose(self.scaling, d_head**-0.5, rel_tol=1e-9))
        )

    def describe(self, d_head: int) -> dict[str, float | int | None]:
        """JSON-ready description: the scaling actually used, window and soft-cap."""
        return {
            "scaling": self.scale(d_head),
            "sliding_window": self.sliding_window,
            "softcap": None if self.softcap is None else float(self.softcap),
        }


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
    # Optional per-layer attention of query/key/value records (scaling, sliding window,
    # soft-capping): how analyses that recompute attention must do it. None: plain causal
    # softmax attention scaled by 1 / sqrt(d_head).
    attention: dict[int, AttentionSpec] | None = None
    # Optional per-record output biases of weight records ``[out_dim, in_dim]``: one value per
    # matrix row, added to the projection output ``W x`` (e.g. the k_proj bias of a key head).
    output_biases: dict[tuple[int, int | None], torch.Tensor] | None = None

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
        if self.attention is not None:
            layers = {record.layer for record in records}
            if set(self.attention) != layers or not all(
                isinstance(spec, AttentionSpec) for spec in self.attention.values()
            ):
                raise RecordValidationError(
                    "TargetBundle.attention must hold one AttentionSpec per record layer"
                )
        if self.output_biases is not None:
            shapes = {(record.layer, record.unit): record.matrix.shape for record in records}
            for coordinate, bias in self.output_biases.items():
                if coordinate not in shapes:
                    raise RecordValidationError(f"output bias {coordinate} has no matching record")
                if (
                    not isinstance(bias, torch.Tensor)
                    or bias.ndim != 1
                    or bias.shape[0] != shapes[coordinate][0]
                ):
                    raise RecordValidationError(
                        f"output bias {coordinate} must be a vector with one value per matrix row"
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
