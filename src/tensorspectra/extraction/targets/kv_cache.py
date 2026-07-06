"""Post-RoPE key/value extraction from Hugging Face ``past_key_values``."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from tensorspectra.config import TensorSpectraConfig
from tensorspectra.extraction.driver import CaptureError
from tensorspectra.extraction.records import MatrixRecord, TargetBundle
from tensorspectra.extraction.registry import (
    ArchitectureSupport,
    SupportStatus,
    TargetPlugin,
)
from tensorspectra.models import describe


def _cache_layers(cache: Any) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    if cache is None:
        raise CaptureError("model output did not contain past_key_values")
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            keys = getattr(layer, "keys", None)
            values = getattr(layer, "values", None)
            if keys is None or values is None:
                raise CaptureError("an uninitialized cache layer was returned")
            yield keys, values
        return
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        yield from zip(cache.key_cache, cache.value_cache, strict=True)
        return
    try:
        layers = iter(cache)
    except TypeError as exc:
        raise CaptureError(f"unsupported past_key_values type: {type(cache).__name__}") from exc
    for layer in layers:
        if not isinstance(layer, (tuple, list)) or len(layer) < 2:
            raise CaptureError("legacy cache layers must contain a key/value pair")
        yield layer[0], layer[1]


def _normalize_cache_tensor(
    tensor: torch.Tensor,
    *,
    name: str,
    sequence_length: int,
    n_kv_heads: int,
    d_head: int,
) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise CaptureError(f"{name} cache entry is not a torch.Tensor")
    if tensor.ndim == 3 and tensor.shape[0] == n_kv_heads:
        tensor = tensor.unsqueeze(0)
    if tensor.ndim != 4 or tensor.shape[0] != 1 or tensor.shape[1] != n_kv_heads:
        raise CaptureError(
            f"{name} cache shape {tuple(tensor.shape)} is incompatible with "
            f"[1, {n_kv_heads}, S, {d_head}]"
        )
    if tensor.shape[-2:] == (sequence_length, d_head):
        return tensor
    if tensor.shape[-2:] == (d_head, sequence_length):
        return tensor.transpose(-2, -1)
    raise CaptureError(
        f"{name} cache shape {tuple(tensor.shape)} does not contain "
        f"sequence/head dimensions ({sequence_length}, {d_head})"
    )


def _expand_gqa(tensor: torch.Tensor, factor: int) -> torch.Tensor:
    if factor == 1:
        return tensor
    return tensor.repeat_interleave(factor, dim=1)


class KVCachePlugin(TargetPlugin):
    names = ("kv_cache.K", "kv_cache.V")
    static = False
    architecture_support = ArchitectureSupport.UNIVERSAL

    def support(self, model: PreTrainedModel, config: TensorSpectraConfig) -> SupportStatus:
        if config.targets.kv_cache.source != "past_key_values":
            return SupportStatus(
                supported=False,
                level=ArchitectureSupport.PER_FAMILY,
                reason="Step 3 implements source='past_key_values'; hook capture lands in Step 12",
            )
        try:
            describe(model)
        except ValueError as exc:
            return SupportStatus(
                supported=False,
                level=ArchitectureSupport.BEST_EFFORT,
                reason=str(exc),
            )
        return SupportStatus(supported=True, level=self.architecture_support)

    def forward_kwargs(
        self, selected_names: tuple[str, ...], config: TensorSpectraConfig
    ) -> dict[str, Any]:
        return {"use_cache": True}

    def extract(
        self,
        output: ModelOutput,
        state: Any,
        model: PreTrainedModel,
        input_ids: torch.Tensor,
        selected_names: tuple[str, ...],
        config: TensorSpectraConfig,
    ) -> dict[str, TargetBundle]:
        metadata = describe(model)
        sequence_length = input_ids.shape[-1]
        cache = getattr(output, "past_key_values", None)
        layers = list(_cache_layers(cache))
        if len(layers) != metadata["n_layers"]:
            raise CaptureError(
                f"cache returned {len(layers)} layers; model metadata declares "
                f"{metadata['n_layers']}"
            )

        normalized: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer_index, (keys, values) in enumerate(layers):
            normalized_keys = _normalize_cache_tensor(
                keys,
                name=f"layer {layer_index} key",
                sequence_length=sequence_length,
                n_kv_heads=metadata["n_kv_heads"],
                d_head=metadata["d_head"],
            )
            normalized_values = _normalize_cache_tensor(
                values,
                name=f"layer {layer_index} value",
                sequence_length=sequence_length,
                n_kv_heads=metadata["n_kv_heads"],
                d_head=metadata["d_head"],
            )
            if normalized_keys.shape != normalized_values.shape:
                raise CaptureError(f"layer {layer_index} key/value cache shapes do not match")
            normalized.append((normalized_keys, normalized_values))

        runtime_dtype = normalized[0][0].dtype
        if any(
            keys.dtype != runtime_dtype or values.dtype != runtime_dtype
            for keys, values in normalized
        ):
            raise CaptureError("all key/value cache layers must share one runtime dtype")

        expand = config.targets.kv_cache.expand_gqa
        factor = metadata["gqa_factor"] if expand else 1
        n_units = metadata["n_heads"] if expand else metadata["n_kv_heads"]
        bundles: dict[str, TargetBundle] = {}
        for target in selected_names:
            is_key = target == "kv_cache.K"
            records: list[MatrixRecord] = []
            for layer_index, pair in enumerate(normalized):
                tensor = _expand_gqa(pair[0] if is_key else pair[1], factor)
                for unit in range(n_units):
                    matrix = tensor[0, unit].detach().to(dtype=torch.float32).contiguous()
                    records.append(
                        MatrixRecord(
                            target=target,
                            layer=layer_index,
                            unit=unit,
                            matrix=matrix,
                            axes={"rows": "tokens", "cols": "channels"},
                            flags={
                                "rope_applied": metadata["rope"] if is_key else False,
                                "hook_point": None,
                            },
                        )
                    )
            bundles[target] = TargetBundle(
                target=target,
                static=False,
                records=records,
                meta={
                    "n_layers": metadata["n_layers"],
                    "n_units": n_units,
                    "R": sequence_length,
                    "C": metadata["d_head"],
                    "runtime_dtype": str(runtime_dtype).removeprefix("torch."),
                    "kernel_forced": False,
                },
            )
        return bundles
