"""Static decoder projection-weight extraction from checkpoint modules."""

from __future__ import annotations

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
            )
        return bundles
