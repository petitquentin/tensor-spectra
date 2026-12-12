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

from .common import (
    apply_rotary,
    attention_module,
    attention_specs,
    decoder_layers,
    detached_fp32,
    dtype_name,
    hook_point_name,
    project_heads,
    projection_biases,
    projection_norm_issue,
    qk_norm_applied,
    rotary_issue,
    rotation_for,
    rotation_needed,
)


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
        if not supported:
            return SupportStatus(
                False,
                self.architecture_support,
                "query hooks require decoder layers with self-attention q_proj",
            )
        try:
            architecture = describe(model)
        except ValueError as exc:
            return SupportStatus(False, self.architecture_support, str(exc))
        for layer in layers or ():
            attention = attention_module(layer)
            issue = projection_norm_issue(
                attention, {"q": architecture["n_heads"]}, architecture["d_head"]
            ) or (
                rotary_issue(attention)
                if rotation_needed(config.targets.queries.rope, config)
                else None
            )
            if issue is not None:
                return SupportStatus(False, self.architecture_support, issue)
        return SupportStatus(True, self.architecture_support)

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
        captured: list[tuple[torch.Tensor, Any] | None] = [None] * len(layers)
        handles = []

        def hook_for(layer_index: int):
            def hook(
                module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
            ) -> None:
                hidden_states = kwargs.get("hidden_states", args[0] if args else None)
                if not isinstance(hidden_states, torch.Tensor):
                    raise CaptureError("query hook did not receive hidden states")
                queries = project_heads(
                    module,
                    "q",
                    hidden_states,
                    architecture["n_heads"],
                    architecture["d_head"],
                    apply_norm=config.targets.queries.qk_norm == "apply",
                )
                rotation = None
                if config.targets.queries.rope == "post":
                    queries = apply_rotary(queries, kwargs.get("position_embeddings"), module)
                else:
                    rotation = rotation_for(module, kwargs.get("position_embeddings"))
                captured[layer_index] = (queries, rotation)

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
        if len(state) != architecture["n_layers"] or any(item is None for item in state):
            raise CaptureError("query hooks did not capture every decoder layer")
        captured_rotations = [rotation for _, rotation in state]
        rotations = (
            dict(enumerate(captured_rotations))
            if all(rotation is not None for rotation in captured_rotations)
            else None
        )
        state = [queries for queries, _ in state]
        runtime_dtype = state[0].dtype
        offsets: dict[tuple[int, int | None], torch.Tensor] | None = {}
        for layer_index, layer in enumerate(decoder_layers(model) or []):
            module = attention_module(layer)
            biases = (
                projection_biases(
                    module,
                    "q",
                    architecture["n_heads"],
                    architecture["d_head"],
                    apply_norm=config.targets.queries.qk_norm == "apply",
                )
                if module is not None
                else None
            )
            if biases is None:
                offsets = None
                break
            offsets.update({(layer_index, head): bias for head, bias in enumerate(biases)})
        norm_applied = qk_norm_applied(model, "q", config.targets.queries.qk_norm)
        records = [
            MatrixRecord(
                target="queries.Q",
                layer=layer,
                unit=head,
                matrix=detached_fp32(state[layer][0, head]),
                axes={"rows": "tokens", "cols": "channels"},
                flags={
                    "rope_applied": config.targets.queries.rope == "post",
                    "hook_point": hook_point_name(config.targets.queries.rope),
                    "qk_norm_applied": norm_applied,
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
                offsets=offsets or None,
                rotations=rotations,
                attention=attention_specs(model),
            )
        }
