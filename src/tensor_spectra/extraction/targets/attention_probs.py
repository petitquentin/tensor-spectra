"""Eager causal-attention probability extraction with a hard length guard."""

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

from .common import attention_module, decoder_layers, detached_fp32, dtype_name


class AttentionProbsPlugin(TargetPlugin):
    names = ("attention_probs",)
    architecture_support = ArchitectureSupport.BEST_EFFORT

    def support(self, model: PreTrainedModel, config: TensorSpectraConfig) -> SupportStatus:
        maximum = config.targets.attention_probs.max_sequence_length
        requested = max(config.data.sequence_lengths)
        if requested > maximum:
            return SupportStatus(
                False,
                self.architecture_support,
                f"requested sequence length {requested} exceeds max_sequence_length {maximum}",
            )
        layers = decoder_layers(model)
        supported = bool(layers and all(attention_module(layer) is not None for layer in layers))
        return SupportStatus(
            supported,
            self.architecture_support,
            None
            if supported
            else "eager attention capture requires visible decoder attention modules",
        )

    def validate_input(
        self,
        model: PreTrainedModel,
        input_ids: torch.Tensor,
        config: TensorSpectraConfig,
    ) -> None:
        maximum = config.targets.attention_probs.max_sequence_length
        if input_ids.shape[-1] > maximum:
            raise CaptureError(
                f"attention_probs sequence length {input_ids.shape[-1]} exceeds "
                f"max_sequence_length {maximum}"
            )

    def forward_kwargs(
        self, selected_names: tuple[str, ...], config: TensorSpectraConfig
    ) -> dict[str, Any]:
        return {"output_attentions": True}

    @contextmanager
    def capture_context(
        self,
        model: PreTrainedModel,
        selected_names: tuple[str, ...],
        config: TensorSpectraConfig,
    ) -> Iterator[dict[str, Any]]:
        configurations = []
        seen: set[int] = set()
        layers = decoder_layers(model) or ()
        captured: list[torch.Tensor | None] = [None] * len(layers)
        runtime_dtypes: list[torch.dtype] = []
        handles = []

        def hook_for(layer_index: int):
            def hook(module: torch.nn.Module, args: tuple[Any, ...], output: Any) -> Any:
                weights = (
                    output[1] if isinstance(output, (tuple, list)) and len(output) > 1 else None
                )
                if not isinstance(weights, torch.Tensor):
                    return None
                # Move each layer's probabilities off the accelerator as soon as they exist and
                # hand the CPU copy on: otherwise every layer stays on the device until the
                # forward ends (n_layers x heads x T^2, ~17 GB for a 1B model at T=4096).
                # Converting here, one layer at a time, also avoids holding every layer in
                # both the runtime dtype and float32 when records are built.
                runtime_dtypes.append(weights.dtype)
                host = weights.detach().to(device="cpu").to(dtype=torch.float32)
                captured[layer_index] = host
                return type(output)((output[0], host, *output[2:]))

            return hook

        for owner in (model, *(attention_module(layer) for layer in layers)):
            owner_config = getattr(owner, "config", None)
            if owner_config is not None and id(owner_config) not in seen:
                seen.add(id(owner_config))
                configurations.append(
                    (owner_config, getattr(owner_config, "_attn_implementation", None))
                )
                owner_config._attn_implementation = "eager"
        try:
            for index, layer in enumerate(layers):
                module = attention_module(layer)
                if module is not None:
                    handles.append(module.register_forward_hook(hook_for(index)))
            yield {
                "forced": True,
                "implementation": "eager",
                "attentions": captured,
                "runtime_dtypes": runtime_dtypes,
            }
        finally:
            for handle in handles:
                handle.remove()
            for owner_config, previous in configurations:
                owner_config._attn_implementation = previous

    def extract(
        self,
        output: ModelOutput,
        state: dict[str, Any],
        model: PreTrainedModel,
        input_ids: torch.Tensor,
        selected_names: tuple[str, ...],
        config: TensorSpectraConfig,
    ) -> dict[str, TargetBundle]:
        attentions = state.get("attentions")
        architecture = describe(model)
        if not isinstance(attentions, (tuple, list)) or len(attentions) != architecture["n_layers"]:
            raise CaptureError("eager model forward did not return attention probabilities")
        if any(not isinstance(tensor, torch.Tensor) for tensor in attentions):
            raise CaptureError("attention probability output contains a non-tensor layer")
        records = [
            MatrixRecord(
                target="attention_probs",
                layer=layer,
                unit=head,
                matrix=detached_fp32(attentions[layer][0, head]),
                axes={"rows": "query_tokens", "cols": "key_tokens"},
                flags={"rope_applied": None, "hook_point": "eager_attention_probs"},
            )
            for layer in range(architecture["n_layers"])
            for head in range(architecture["n_heads"])
        ]
        return {
            "attention_probs": TargetBundle(
                target="attention_probs",
                static=False,
                records=records,
                meta={
                    "n_layers": architecture["n_layers"],
                    "n_units": architecture["n_heads"],
                    "R": input_ids.shape[-1],
                    "C": input_ids.shape[-1],
                    "runtime_dtype": dtype_name(
                        (state.get("runtime_dtypes") or [attentions[0].dtype])[0]
                    ),
                    "kernel_forced": bool(state["forced"]),
                },
            )
        }
