"""Shared-forward-pass extraction orchestration."""

from __future__ import annotations

from contextlib import ExitStack
from typing import Any

import torch
from transformers import PreTrainedModel

from tensor_spectra.config import TensorSpectraConfig
from tensor_spectra.extraction.records import TargetBundle
from tensor_spectra.extraction.registry import TargetRegistry


class CaptureError(RuntimeError):
    """Raised when a model forward cannot be normalized into target bundles."""


def _merge_forward_kwargs(destination: dict[str, Any], additions: dict[str, Any]) -> None:
    for key, value in additions.items():
        if key in destination and destination[key] != value:
            raise CaptureError(f"target plugins requested conflicting forward value for '{key}'")
        destination[key] = value


def capture_targets(
    model: PreTrainedModel,
    input_ids: torch.Tensor | None,
    config: TensorSpectraConfig,
    *,
    attention_mask: torch.Tensor | None = None,
    registry: TargetRegistry | None = None,
    include_static: bool = True,
) -> dict[str, TargetBundle]:
    """Capture selected static targets and all activation targets in one shared pass."""
    from tensor_spectra.extraction import default_registry

    active_registry = registry or default_registry
    selected = tuple(config.targets.selected)
    active_registry.validate(selected, model, config)
    plugin_groups = active_registry.plugins_for(selected)
    static_groups = tuple(group for group in plugin_groups if group[0].static)
    activation_groups = tuple(group for group in plugin_groups if not group[0].static)

    bundles: dict[str, TargetBundle] = {}
    if include_static:
        for plugin, names in static_groups:
            extracted = plugin.extract_static(model, names, config)
            _validate_plugin_result(plugin, names, extracted)
            bundles.update(extracted)

    # Static targets whose whitening needs projection inputs ride along the same forward.
    calibrating = tuple(
        (plugin, calibrated)
        for plugin, names in static_groups
        if include_static and (calibrated := plugin.calibration_names(names, config))
    )
    if not activation_groups and not calibrating:
        return bundles

    if input_ids is None and not activation_groups:
        raise CaptureError(
            "whitening weight targets needs calibration inputs: pass input_ids to capture them"
        )
    if not isinstance(input_ids, torch.Tensor) or input_ids.ndim != 2:
        raise CaptureError("input_ids must be a two-dimensional torch.Tensor")
    if input_ids.shape[0] != 1:
        raise CaptureError("Step 3 capture operates on one sample at a time (batch size must be 1)")
    if input_ids.shape[1] <= 0:
        raise CaptureError("input_ids sequence length must be positive")
    if input_ids.dtype not in {torch.int32, torch.int64}:
        raise CaptureError("input_ids must use an integer token dtype (int32 or int64)")
    if bool((input_ids < 0).any()):
        raise CaptureError("input_ids must not contain negative token IDs")
    if attention_mask is not None and attention_mask.shape != input_ids.shape:
        raise CaptureError("attention_mask must have the same shape as input_ids")

    for plugin, _ in activation_groups:
        plugin.validate_input(model, input_ids, config)

    forward_kwargs: dict[str, Any] = {"input_ids": input_ids, "return_dict": True}
    if attention_mask is not None:
        forward_kwargs["attention_mask"] = attention_mask
    for plugin, names in activation_groups:
        _merge_forward_kwargs(forward_kwargs, plugin.forward_kwargs(names, config))

    with ExitStack() as stack:
        states = {
            plugin: stack.enter_context(plugin.capture_context(model, names, config))
            for plugin, names in activation_groups
        }
        calibration_states = [
            (plugin, stack.enter_context(plugin.calibration_context(model, names, config)))
            for plugin, names in calibrating
        ]
        with torch.inference_mode():
            output = model(**forward_kwargs)
        for plugin, names in activation_groups:
            extracted = plugin.extract(
                output,
                states[plugin],
                model,
                input_ids,
                names,
                config,
            )
            _validate_plugin_result(plugin, names, extracted)
            bundles.update(extracted)
        for plugin, state in calibration_states:
            bundles = plugin.attach_calibration(bundles, state, model, config)
    return bundles


def _validate_plugin_result(
    plugin: object,
    names: tuple[str, ...],
    extracted: dict[str, TargetBundle],
) -> None:
    unexpected = set(extracted) - set(names)
    missing = set(names) - set(extracted)
    if unexpected or missing:
        raise CaptureError(
            f"plugin {type(plugin).__name__} returned wrong targets; "
            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
        )
