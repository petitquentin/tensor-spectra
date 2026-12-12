"""Shared-forward-pass extraction orchestration with per-target failure isolation."""

from __future__ import annotations

import gc
import inspect
from collections.abc import Sequence
from contextlib import ExitStack
from functools import partial
from typing import Any

import torch
from transformers import PreTrainedModel

from tensor_spectra.config import TensorSpectraConfig
from tensor_spectra.extraction.records import TargetBundle
from tensor_spectra.extraction.registry import TargetPlugin, TargetRegistry
from tensor_spectra.models import reject_offloaded

_Group = tuple[TargetPlugin, tuple[str, ...]]


class CaptureError(RuntimeError):
    """Raised when a model forward cannot be normalized into target bundles."""


def _merge_forward_kwargs(destination: dict[str, Any], additions: dict[str, Any]) -> None:
    for key, value in additions.items():
        if key in destination and destination[key] != value:
            raise CaptureError(f"target plugins requested conflicting forward value for '{key}'")
        destination[key] = value


def _last_logit_kwargs(model: PreTrainedModel) -> dict[str, int]:
    """Ask the model for the last position's logits only, when its forward supports it.

    No target reads the logits, and at long context the full ``[L, vocab]`` tensor dominates
    the forward's memory (about 9 GiB in float32 for a 152k vocabulary at 16k tokens).
    Transformers 4.45-4.49 name the argument ``num_logits_to_keep``; later versions
    ``logits_to_keep``. Models whose forward takes neither get the full logits as before.
    """
    try:
        parameters = inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return {}
    for name in ("logits_to_keep", "num_logits_to_keep"):
        if name in parameters:
            return {name: 1}
    return {}


def _describe(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _record(failures: dict[str, str], names: Sequence[str], exc: BaseException) -> None:
    message = _describe(exc)
    for name in names:
        failures[name] = message


def _release_accelerator_memory() -> None:
    """Return memory held by a failed forward (e.g. after an out-of-memory error)."""
    gc.collect()
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def capture_targets(
    model: PreTrainedModel,
    input_ids: torch.Tensor | None,
    config: TensorSpectraConfig,
    *,
    attention_mask: torch.Tensor | None = None,
    registry: TargetRegistry | None = None,
    include_static: bool = True,
    targets: Sequence[str] | None = None,
    failures: dict[str, str] | None = None,
) -> dict[str, TargetBundle]:
    """Capture selected static targets and all activation targets in one shared pass.

    ``targets`` restricts the capture to a subset of ``config.targets.selected``.

    Without ``failures`` the first error is raised. With a ``failures`` dict, a failing
    plugin only loses its own targets: each is recorded as ``target -> "Type: message"`` and
    left out of the returned bundles, while the other targets are still captured. When the
    shared forward itself fails, it is replayed once per plugin so that only the plugins
    that still fail alone are recorded. Errors common to every target (invalid
    ``input_ids``, unsupported targets, offloaded models) are always raised.
    """
    from tensor_spectra.extraction import default_registry

    reject_offloaded(model)

    active_registry = registry or default_registry
    selected = tuple(config.targets.selected if targets is None else targets)
    active_registry.validate(selected, model, config)
    plugin_groups = active_registry.plugins_for(selected)
    static_groups = tuple(group for group in plugin_groups if group[0].static)
    activation_groups = tuple(group for group in plugin_groups if not group[0].static)
    errors: dict[str, str] | None = None if failures is None else {}

    bundles: dict[str, TargetBundle] = {}
    captured_static: list[_Group] = []
    if include_static:
        for plugin, names in static_groups:
            try:
                extracted = plugin.extract_static(model, names, config)
                _validate_plugin_result(plugin, names, extracted)
            except Exception as exc:
                if errors is None:
                    raise
                _record(errors, names, exc)
                continue
            bundles.update(extracted)
            captured_static.append((plugin, names))

    # Static targets whose whitening needs projection inputs ride along the same forward.
    calibrating = tuple(
        (plugin, calibrated)
        for plugin, names in captured_static
        if (calibrated := plugin.calibration_names(names, config))
    )
    if not activation_groups and not calibrating:
        return _finish(bundles, errors, failures)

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

    valid_groups: list[_Group] = []
    for plugin, names in activation_groups:
        try:
            plugin.validate_input(model, input_ids, config)
        except Exception as exc:
            if errors is None:
                raise
            _record(errors, names, exc)
            continue
        valid_groups.append((plugin, names))

    base_kwargs: dict[str, Any] = {
        "input_ids": input_ids,
        "return_dict": True,
        **_last_logit_kwargs(model),
    }
    if attention_mask is not None:
        base_kwargs["attention_mask"] = attention_mask
    shared_forward = partial(_shared_forward, model, input_ids, base_kwargs, config, errors)

    participants = [
        *((group, False) for group in valid_groups),
        *((group, True) for group in calibrating),
    ]
    if not participants:
        return _finish(bundles, errors, failures)
    try:
        bundles = shared_forward(tuple(valid_groups), calibrating, bundles)
        forward_error = None
    except Exception as exc:
        if errors is None:
            raise
        # Keep only the message: the traceback holds the failed forward's tensors.
        forward_error = _describe(exc)
    if forward_error is None:
        return _finish(bundles, errors, failures)

    # Errors recorded before the forward failed are re-evaluated by the replays below.
    for (_, names), _ in participants:
        for name in names:
            errors.pop(name, None)
    if len(participants) == 1:
        for name in participants[0][0][1]:
            errors[name] = forward_error
        return _finish(bundles, errors, failures)
    # Replay the forward once per plugin so a single faulty capture (typically an
    # out-of-memory error) only fails its own targets.
    for group, is_calibration in participants:
        _release_accelerator_memory()
        try:
            bundles = shared_forward(
                () if is_calibration else (group,),
                (group,) if is_calibration else (),
                bundles,
            )
        except Exception as exc:
            _record(errors, group[1], exc)
    _release_accelerator_memory()
    return _finish(bundles, errors, failures)


def _shared_forward(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    base_kwargs: dict[str, Any],
    config: TensorSpectraConfig,
    errors: dict[str, str] | None,
    activation_groups: tuple[_Group, ...],
    calibrating: tuple[_Group, ...],
    bundles: dict[str, TargetBundle],
) -> dict[str, TargetBundle]:
    """Run one forward for ``activation_groups`` and ``calibrating``; return updated bundles.

    Failures of one plugin's hooks, extraction, or calibration are isolated in ``errors``;
    a failure of the forward itself is raised.
    """
    forward_kwargs = dict(base_kwargs)
    bundles = dict(bundles)
    with ExitStack() as stack:
        states: list[tuple[TargetPlugin, tuple[str, ...], Any]] = []
        for plugin, names in activation_groups:
            try:
                merged = dict(forward_kwargs)
                _merge_forward_kwargs(merged, plugin.forward_kwargs(names, config))
                state = stack.enter_context(plugin.capture_context(model, names, config))
            except Exception as exc:
                if errors is None:
                    raise
                _record(errors, names, exc)
                continue
            forward_kwargs = merged
            states.append((plugin, names, state))
        calibration_states: list[tuple[TargetPlugin, tuple[str, ...], Any]] = []
        for plugin, names in calibrating:
            try:
                state = stack.enter_context(plugin.calibration_context(model, names, config))
            except Exception as exc:
                if errors is None:
                    raise
                _record(errors, names, exc)
                continue
            calibration_states.append((plugin, names, state))
        if not states and not calibration_states:
            return bundles
        with torch.inference_mode():
            output = model(**forward_kwargs)
        for plugin, names, state in states:
            try:
                extracted = plugin.extract(output, state, model, input_ids, names, config)
                _validate_plugin_result(plugin, names, extracted)
            except Exception as exc:
                if errors is None:
                    raise
                _record(errors, names, exc)
                continue
            bundles.update(extracted)
        for plugin, names, state in calibration_states:
            try:
                bundles = plugin.attach_calibration(bundles, state, model, config)
            except Exception as exc:
                if errors is None:
                    raise
                _record(errors, names, exc)
    return bundles


def _finish(
    bundles: dict[str, TargetBundle],
    errors: dict[str, str] | None,
    failures: dict[str, str] | None,
) -> dict[str, TargetBundle]:
    """Drop failed targets (e.g. a static target whose calibration failed) and report them."""
    if errors is None or failures is None:
        return bundles
    failures.update(errors)
    return {name: bundle for name, bundle in bundles.items() if name not in errors}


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
