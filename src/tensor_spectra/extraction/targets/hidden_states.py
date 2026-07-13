"""Portable hidden-state extraction through model forward outputs."""

from __future__ import annotations

from typing import Any

import torch
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from tensor_spectra.config import TensorSpectraConfig
from tensor_spectra.extraction.driver import CaptureError
from tensor_spectra.extraction.records import MatrixRecord, TargetBundle
from tensor_spectra.extraction.registry import ArchitectureSupport, TargetPlugin
from tensor_spectra.models import describe

from .common import detached_fp32, dtype_name


class HiddenStatesPlugin(TargetPlugin):
    names = ("hidden_states",)
    architecture_support = ArchitectureSupport.UNIVERSAL

    def forward_kwargs(
        self, selected_names: tuple[str, ...], config: TensorSpectraConfig
    ) -> dict[str, Any]:
        return {"output_hidden_states": True}

    def extract(
        self,
        output: ModelOutput,
        state: Any,
        model: PreTrainedModel,
        input_ids: torch.Tensor,
        selected_names: tuple[str, ...],
        config: TensorSpectraConfig,
    ) -> dict[str, TargetBundle]:
        hidden_states = getattr(output, "hidden_states", None)
        if not isinstance(hidden_states, (tuple, list)) or not hidden_states:
            raise CaptureError("model did not return hidden_states")
        architecture = describe(model)
        expected = architecture["n_layers"] + 1
        if len(hidden_states) != expected:
            raise CaptureError(f"expected {expected} hidden states, received {len(hidden_states)}")
        start = 0 if config.targets.hidden_states.include_embeddings else 1
        selected = hidden_states[start:]
        records = [
            MatrixRecord(
                target="hidden_states",
                layer=index,
                unit=None,
                matrix=detached_fp32(tensor[0]),
                axes={"rows": "tokens", "cols": "channels"},
                flags={"rope_applied": None, "hook_point": "model.hidden_states"},
            )
            for index, tensor in enumerate(hidden_states)
            if index >= start
        ]
        first = selected[0]
        return {
            "hidden_states": TargetBundle(
                target="hidden_states",
                static=False,
                records=records,
                meta={
                    "n_layers": len(records),
                    "n_units": 1,
                    "R": input_ids.shape[-1],
                    "C": architecture["hidden_size"],
                    "runtime_dtype": dtype_name(first.dtype),
                    "kernel_forced": False,
                },
            )
        }
