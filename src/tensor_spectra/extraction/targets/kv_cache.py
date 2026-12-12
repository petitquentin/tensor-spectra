"""Key/value extraction from ``past_key_values`` or attention-input hooks (pre/post RoPE)."""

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
    hook_point_name,
    project_heads,
    projection_biases,
    projection_norm_issue,
    qk_norm_applied,
    rotary_issue,
    rotation_for,
    rotation_needed,
)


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


def _bias_offsets(
    layers: Any, kind: str, metadata: Any, factor: int, *, apply_norm: bool
) -> dict[tuple[int, int | None], torch.Tensor] | None:
    """Per-head ``k_proj``/``v_proj`` biases keyed like the records, if every layer has one."""
    offsets: dict[tuple[int, int | None], torch.Tensor] = {}
    for layer_index, layer in enumerate(layers):
        module = attention_module(layer)
        biases = (
            projection_biases(
                module, kind, metadata["n_kv_heads"], metadata["d_head"], apply_norm=apply_norm
            )
            if module is not None
            else None
        )
        if biases is None:
            return None
        for unit in range(len(biases) * factor):
            offsets[(layer_index, unit)] = biases[unit // factor]
    return offsets or None


class KVCachePlugin(TargetPlugin):
    names = ("kv_cache.K", "kv_cache.V")
    static = False
    architecture_support = ArchitectureSupport.UNIVERSAL

    def support(self, model: PreTrainedModel, config: TensorSpectraConfig) -> SupportStatus:
        if config.targets.kv_cache.source == "hooks":
            layers = decoder_layers(model)
            supported = bool(
                layers
                and all(
                    (module := attention_module(layer)) is not None
                    and hasattr(module, "k_proj")
                    and hasattr(module, "v_proj")
                    for layer in layers
                )
            )
            if not supported:
                return SupportStatus(
                    supported=False,
                    level=ArchitectureSupport.PER_FAMILY,
                    reason="KV hooks require decoder attention modules with k_proj and v_proj",
                )
            try:
                metadata = describe(model)
            except ValueError as exc:
                return SupportStatus(False, ArchitectureSupport.PER_FAMILY, str(exc))
            heads = {"k": metadata["n_kv_heads"], "v": metadata["n_kv_heads"]}
            for layer in layers or ():
                attention = attention_module(layer)
                issue = projection_norm_issue(attention, heads, metadata["d_head"]) or (
                    rotary_issue(attention)
                    if rotation_needed(config.targets.kv_cache.rope, config)
                    else None
                )
                if issue is not None:
                    return SupportStatus(False, ArchitectureSupport.PER_FAMILY, issue)
            return SupportStatus(supported=True, level=ArchitectureSupport.PER_FAMILY)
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
        return {"use_cache": True} if config.targets.kv_cache.source == "past_key_values" else {}

    @contextmanager
    def capture_context(
        self,
        model: PreTrainedModel,
        selected_names: tuple[str, ...],
        config: TensorSpectraConfig,
    ) -> Iterator[list[tuple[torch.Tensor, torch.Tensor, Any] | None] | None]:
        if config.targets.kv_cache.source == "past_key_values":
            yield None
            return
        layers = decoder_layers(model)
        if layers is None:
            raise CaptureError("KV hooks could not locate decoder layers")
        metadata = describe(model)
        apply_norm = config.targets.kv_cache.qk_norm == "apply"
        captured: list[tuple[torch.Tensor, torch.Tensor, Any] | None] = [None] * len(layers)
        handles = []

        def hook_for(layer_index: int):
            def hook(
                module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
            ) -> None:
                hidden_states = kwargs.get("hidden_states", args[0] if args else None)
                if not isinstance(hidden_states, torch.Tensor):
                    raise CaptureError("KV hook did not receive hidden states")
                # Recompute the cached tensors, including any per-projection normalization
                # applied before RoPE (Qwen3 k_norm) unless qk_norm='skip'.
                keys, values = (
                    project_heads(
                        module,
                        kind,
                        hidden_states,
                        metadata["n_kv_heads"],
                        metadata["d_head"],
                        apply_norm=apply_norm,
                    )
                    for kind in ("k", "v")
                )
                rotation = None
                if config.targets.kv_cache.rope == "post":
                    keys = apply_rotary(keys, kwargs.get("position_embeddings"), module)
                else:
                    rotation = rotation_for(module, kwargs.get("position_embeddings"))
                captured[layer_index] = (keys, values, rotation)

            return hook

        try:
            for index, layer in enumerate(layers):
                module = attention_module(layer)
                if module is None:
                    raise CaptureError(f"layer {index} has no supported attention module")
                handles.append(module.register_forward_pre_hook(hook_for(index), with_kwargs=True))
            yield captured
        finally:
            for handle in handles:
                handle.remove()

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
        rotations = None
        if config.targets.kv_cache.source == "hooks":
            if not isinstance(state, list) or any(layer is None for layer in state):
                raise CaptureError("KV hooks did not capture every decoder layer")
            layers = [(keys, values) for keys, values, _ in state]
            captured_rotations = [rotation for _, _, rotation in state]
            if all(rotation is not None for rotation in captured_rotations):
                rotations = dict(enumerate(captured_rotations))
        else:
            cache = getattr(output, "past_key_values", None)
            layers = list(_cache_layers(cache))
        if len(layers) != metadata["n_layers"]:
            raise CaptureError(
                f"cache returned {len(layers)} layers; model metadata declares "
                f"{metadata['n_layers']}"
            )
        attention = attention_specs(model)
        if attention is not None and len(attention) != metadata["n_layers"]:
            attention = None
        if config.targets.kv_cache.source == "past_key_values" and attention is not None:
            for layer_index, (keys, _) in enumerate(layers):
                window = attention[layer_index].sliding_window
                if (
                    window is not None
                    and isinstance(keys, torch.Tensor)
                    and keys.ndim >= 2
                    and sequence_length not in keys.shape[-2:]
                ):
                    raise CaptureError(
                        f"layer {layer_index} uses sliding-window attention (window {window}): "
                        f"its cache keeps only the last tokens, not all {sequence_length}; "
                        "capture keys and values with targets.kv_cache.source: hooks"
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
        hook_point = (
            hook_point_name(config.targets.kv_cache.rope)
            if config.targets.kv_cache.source == "hooks"
            else None
        )
        apply_norm = config.targets.kv_cache.qk_norm == "apply"
        decoder = decoder_layers(model) or []
        bundles: dict[str, TargetBundle] = {}
        for target in selected_names:
            is_key = target == "kv_cache.K"
            norm_applied = qk_norm_applied(
                model, "k" if is_key else "v", config.targets.kv_cache.qk_norm
            )
            records: list[MatrixRecord] = []
            offsets = _bias_offsets(
                decoder, "k" if is_key else "v", metadata, factor, apply_norm=apply_norm
            )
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
                                "rope_applied": (
                                    metadata["rope"] and config.targets.kv_cache.rope == "post"
                                    if is_key
                                    else False
                                ),
                                "hook_point": hook_point,
                                "qk_norm_applied": norm_applied,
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
                offsets=offsets,
                rotations=rotations if is_key else None,
                attention=attention,
            )
        return bundles
