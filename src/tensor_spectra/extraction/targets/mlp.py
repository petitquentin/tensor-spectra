"""Configurable decoder-MLP activation capture."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from tensor_spectra.config import TensorSpectraConfig
from tensor_spectra.extraction.driver import CaptureError
from tensor_spectra.extraction.records import MatrixRecord, TargetBundle
from tensor_spectra.extraction.registry import (
    ArchitectureSupport,
    SupportStatus,
    TargetPlugin,
)
from tensor_spectra.models import describe

from .common import decoder_layers, detached_fp32, dtype_name, mlp_module


class MLPActivationsPlugin(TargetPlugin):
    names = ("mlp_activations",)
    architecture_support = ArchitectureSupport.PER_FAMILY

    def support(self, model: PreTrainedModel, config: TensorSpectraConfig) -> SupportStatus:
        layers = decoder_layers(model)
        required = ("gate_proj", "up_proj", "down_proj", "act_fn")
        supported = bool(
            layers
            and all(
                (module := mlp_module(layer)) is not None
                and all(hasattr(module, name) for name in required)
                for layer in layers
            )
        )
        return SupportStatus(
            supported,
            self.architecture_support,
            None if supported else "MLP hooks require gated decoder MLP projection modules",
        )

    @contextmanager
    def capture_context(
        self,
        model: PreTrainedModel,
        selected_names: tuple[str, ...],
        config: TensorSpectraConfig,
    ) -> Iterator[list[torch.Tensor]]:
        layers = decoder_layers(model)
        if layers is None:
            raise CaptureError("MLP hook could not locate decoder layers")
        point = config.targets.mlp_activations.point
        captured: list[torch.Tensor | None] = [None] * len(layers)
        handles = []

        def hook_for(layer_index: int):
            def hook(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
                if not args or not isinstance(args[0], torch.Tensor):
                    raise CaptureError("MLP hook did not receive hidden states")
                gate = module.gate_proj(args[0])
                if point == "pre_activation":
                    value = gate
                else:
                    value = module.act_fn(gate)
                    if point == "down_proj_in":
                        value = value * module.up_proj(args[0])
                captured[layer_index] = value

            return hook

        try:
            for index, layer in enumerate(layers):
                module = mlp_module(layer)
                if module is None:
                    raise CaptureError(f"layer {index} has no supported MLP module")
                handles.append(module.register_forward_pre_hook(hook_for(index)))
            yield captured  # type: ignore[misc]
        finally:
            for handle in handles:
                handle.remove()

    def extract(
        self,
        output: ModelOutput,
        state: list[torch.Tensor],
        model: PreTrainedModel,
        input_ids: torch.Tensor,
        selected_names: tuple[str, ...],
        config: TensorSpectraConfig,
    ) -> dict[str, TargetBundle]:
        architecture = describe(model)
        if len(state) != architecture["n_layers"] or any(tensor is None for tensor in state):
            raise CaptureError("MLP hooks did not capture every decoder layer")
        point = config.targets.mlp_activations.point
        records = [
            MatrixRecord(
                target="mlp_activations",
                layer=layer,
                unit=None,
                matrix=detached_fp32(tensor[0]),
                axes={"rows": "tokens", "cols": "channels"},
                flags={"rope_applied": None, "hook_point": point},
            )
            for layer, tensor in enumerate(state)
        ]
        return {
            "mlp_activations": TargetBundle(
                target="mlp_activations",
                static=False,
                records=records,
                meta={
                    "n_layers": architecture["n_layers"],
                    "n_units": 1,
                    "R": input_ids.shape[-1],
                    "C": architecture["d_ff"],
                    "runtime_dtype": dtype_name(state[0].dtype),
                    "kernel_forced": False,
                },
            )
        }
