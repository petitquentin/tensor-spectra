"""Static decoder projection-weight extraction from checkpoint modules."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn
from transformers import PreTrainedModel

from tensor_spectra.config import TensorSpectraConfig
from tensor_spectra.extraction.driver import CaptureError
from tensor_spectra.extraction.records import MatrixRecord, TargetBundle
from tensor_spectra.extraction.registry import (
    ArchitectureSupport,
    SupportStatus,
    TargetPlugin,
)
from tensor_spectra.models import describe

from .common import attention_module, decoder_layers, detached_fp32, dtype_name, mlp_module

_ATTENTION_PROJECTIONS = {"q_proj", "k_proj", "v_proj", "o_proj"}
_MLP_PROJECTIONS = {"up_proj", "gate_proj", "down_proj"}


class WeightsPlugin(TargetPlugin):
    names = tuple(
        f"weights.{name}"
        for name in (
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "up_proj",
            "gate_proj",
            "down_proj",
        )
    )
    static = True
    architecture_support = ArchitectureSupport.BEST_EFFORT

    def _projection(self, layer: nn.Module, name: str) -> nn.Module | None:
        parent = attention_module(layer) if name in _ATTENTION_PROJECTIONS else mlp_module(layer)
        projection = getattr(parent, name, None) if parent is not None else None
        return projection if isinstance(projection, nn.Module) else None

    def support(self, model: PreTrainedModel, config: TensorSpectraConfig) -> SupportStatus:
        layers = decoder_layers(model)
        selected = [
            name.removeprefix("weights.")
            for name in config.targets.selected
            if name.startswith("weights.")
        ]
        supported = bool(
            layers
            and all(
                self._projection(layer, name) is not None for layer in layers for name in selected
            )
        )
        return SupportStatus(
            supported,
            self.architecture_support,
            None
            if supported
            else "weight extraction could not locate every selected decoder projection",
        )

    def calibration_names(
        self, selected_names: tuple[str, ...], config: TensorSpectraConfig
    ) -> tuple[str, ...]:
        whitened = set(config.whitened_targets())
        return tuple(name for name in selected_names if name in whitened and name in self.names)

    @contextmanager
    def calibration_context(
        self,
        model: PreTrainedModel,
        selected_names: tuple[str, ...],
        config: TensorSpectraConfig,
    ) -> Iterator[dict[tuple[int, str], torch.Tensor]]:
        """Record each selected projection's input ``[tokens, in_dim]`` (float32, CPU)."""
        captured: dict[tuple[int, str], torch.Tensor] = {}
        names = [target.removeprefix("weights.") for target in selected_names]
        layers = decoder_layers(model)
        if not names or layers is None:
            yield captured
            return
        # q/k/v (and up/gate) read the same tensor: copy it to the CPU once.
        last: list[Any] = [None, None]

        def hook_for(layer_index: int, name: str) -> Any:
            def hook(module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                value = args[0] if args else next(iter(kwargs.values()))
                if value is not last[0]:
                    last[0] = value
                    # Copy to the CPU: inputs of every layer are kept until analysis.
                    last[1] = value.detach().reshape(-1, value.shape[-1]).to(device="cpu").float()
                captured[(layer_index, name)] = last[1]

            return hook

        handles = []
        try:
            for layer_index, layer in enumerate(layers):
                for name in names:
                    projection = self._projection(layer, name)
                    if projection is None:
                        raise CaptureError(f"layer {layer_index} has no {name} projection")
                    handles.append(
                        projection.register_forward_pre_hook(
                            hook_for(layer_index, name), with_kwargs=True
                        )
                    )
            yield captured
        finally:
            for handle in handles:
                handle.remove()
            last[0] = last[1] = None

    def attach_calibration(
        self,
        bundles: dict[str, TargetBundle],
        state: dict[tuple[int, str], torch.Tensor],
        model: PreTrainedModel,
        config: TensorSpectraConfig,
    ) -> dict[str, TargetBundle]:
        architecture = describe(model)
        updated = dict(bundles)
        for target in self.calibration_names(tuple(bundles), config):
            name = target.removeprefix("weights.")
            bundle = bundles[target]
            calibration: dict[tuple[int, int | None], torch.Tensor] = {}
            for record in bundle.records:
                inputs = state.get((record.layer, name))
                if inputs is None:
                    raise CaptureError(
                        f"no calibration input was captured for layer {record.layer} {name}"
                    )
                if name == "o_proj" and record.unit is not None:
                    width = architecture["d_head"]
                    inputs = inputs[:, record.unit * width : (record.unit + 1) * width]
                calibration[(record.layer, record.unit)] = inputs
            updated[target] = dataclasses.replace(bundle, calibration=calibration)
        return updated

    def _split(
        self, weight: torch.Tensor, name: str, architecture: dict[str, Any]
    ) -> list[torch.Tensor]:
        if name not in _ATTENTION_PROJECTIONS:
            return [weight]
        if name == "o_proj":
            return list(weight.split(architecture["d_head"], dim=1))
        head_count = architecture["n_heads"] if name == "q_proj" else architecture["n_kv_heads"]
        if weight.shape[0] % head_count:
            raise CaptureError(f"{name} output dimension cannot be split across {head_count} heads")
        return list(weight.split(weight.shape[0] // head_count, dim=0))

    def extract_static(
        self,
        model: PreTrainedModel,
        selected_names: tuple[str, ...],
        config: TensorSpectraConfig,
    ) -> dict[str, TargetBundle]:
        layers = decoder_layers(model)
        if layers is None:
            raise CaptureError("weight extraction could not locate decoder layers")
        architecture = describe(model)
        bundles: dict[str, TargetBundle] = {}
        for target in selected_names:
            name = target.removeprefix("weights.")
            records: list[MatrixRecord] = []
            biases: dict[tuple[int, int | None], torch.Tensor] = {}
            runtime_dtype: torch.dtype | None = None
            unit_count = 1
            for layer_index, layer in enumerate(layers):
                projection = self._projection(layer, name)
                weight = getattr(projection, "weight", None)
                if not isinstance(weight, torch.Tensor):
                    raise CaptureError(f"layer {layer_index} has no tensor weight for {name}")
                runtime_dtype = weight.dtype
                matrices = (
                    self._split(weight, name, architecture)
                    if config.targets.weights.per_head_split and name in _ATTENTION_PROJECTIONS
                    else [weight]
                )
                unit_count = len(matrices)
                bias = getattr(projection, "bias", None)
                if isinstance(bias, torch.Tensor) and bias.shape == (weight.shape[0],):
                    # A head's rows carry their slice of the bias; o_proj heads are column
                    # blocks that share the whole output bias, so none is attributed to them.
                    if len(matrices) == 1:
                        biases[(layer_index, None)] = detached_fp32(bias).cpu()
                    elif name != "o_proj":
                        rows = [matrix.shape[0] for matrix in matrices]
                        for unit, part in enumerate(bias.split(rows)):
                            biases[(layer_index, unit)] = detached_fp32(part).cpu()
                records.extend(
                    MatrixRecord(
                        target=target,
                        layer=layer_index,
                        unit=unit if len(matrices) > 1 else None,
                        matrix=detached_fp32(matrix),
                        axes={"rows": "out_dim", "cols": "in_dim"},
                        flags={"rope_applied": None, "hook_point": f"state_dict.{name}.weight"},
                    )
                    for unit, matrix in enumerate(matrices)
                )
            first_shape = records[0].matrix.shape
            bundles[target] = TargetBundle(
                target=target,
                static=True,
                records=records,
                meta={
                    "n_layers": architecture["n_layers"],
                    "n_units": unit_count,
                    "R": first_shape[0],
                    "C": first_shape[1],
                    "runtime_dtype": dtype_name(runtime_dtype or torch.float32),
                    "kernel_forced": False,
                },
                output_biases=biases or None,
            )
        return bundles
