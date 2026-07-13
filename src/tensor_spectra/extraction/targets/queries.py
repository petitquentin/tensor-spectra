"""Architecture-coupled per-head query capture around rotary application."""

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

from .common import apply_rotary, attention_module, decoder_layers, detached_fp32, dtype_name


class QueriesPlugin(TargetPlugin):
    names = ("queries.Q",)
    architecture_support = ArchitectureSupport.PER_FAMILY

    def support(self, model: PreTrainedModel, config: TensorSpectraConfig) -> SupportStatus:
        layers = decoder_layers(model)
        supported = bool(
            layers
            and all(
                (module := attention_module(layer)) is not None and hasattr(module, "q_proj")
                for layer in layers
            )
        )
        return SupportStatus(
            supported,
            self.architecture_support,
            None if supported else "query hooks require decoder layers with self-attention q_proj",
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
            raise CaptureError("query hook could not locate decoder layers")
        architecture = describe(model)
        captured: list[torch.Tensor | None] = [None] * len(layers)
        handles = []

        def hook_for(layer_index: int):
            def hook(
                module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
            ) -> None:
                hidden_states = kwargs.get("hidden_states", args[0] if args else None)
                if not isinstance(hidden_states, torch.Tensor):
                    raise CaptureError("query hook did not receive hidden states")
                projected = module.q_proj(hidden_states)
                queries = projected.view(
                    hidden_states.shape[0],
                    hidden_states.shape[1],
                    architecture["n_heads"],
                    architecture["d_head"],
                ).transpose(1, 2)
                if config.targets.queries.rope == "post":
                    queries = apply_rotary(queries, kwargs.get("position_embeddings"))
                captured[layer_index] = queries

            return hook

        try:
            for index, layer in enumerate(layers):
                module = attention_module(layer)
                if module is None:
                    raise CaptureError(f"layer {index} has no supported attention module")
                handles.append(module.register_forward_pre_hook(hook_for(index), with_kwargs=True))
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
            raise CaptureError("query hooks did not capture every decoder layer")
        runtime_dtype = state[0].dtype
        records = [
            MatrixRecord(
                target="queries.Q",
                layer=layer,
                unit=head,
                matrix=detached_fp32(state[layer][0, head]),
                axes={"rows": "tokens", "cols": "channels"},
                flags={
                    "rope_applied": config.targets.queries.rope == "post",
                    "hook_point": f"self_attn.{config.targets.queries.rope}_rope",
                },
            )
            for layer in range(architecture["n_layers"])
            for head in range(architecture["n_heads"])
        ]
        return {
            "queries.Q": TargetBundle(
                target="queries.Q",
                static=False,
                records=records,
                meta={
                    "n_layers": architecture["n_layers"],
                    "n_units": architecture["n_heads"],
                    "R": input_ids.shape[-1],
                    "C": architecture["d_head"],
                    "runtime_dtype": dtype_name(runtime_dtype),
                    "kernel_forced": False,
                },
            )
        }
