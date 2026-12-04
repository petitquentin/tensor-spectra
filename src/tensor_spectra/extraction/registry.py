"""Extraction target plugin contract and registry."""

from __future__ import annotations

from abc import ABC
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from enum import Enum
from typing import Any

import torch
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from tensor_spectra.config import TensorSpectraConfig
from tensor_spectra.extraction.records import TargetBundle


class ArchitectureSupport(str, Enum):
    UNIVERSAL = "universal"
    PER_FAMILY = "per_family"
    BEST_EFFORT = "best_effort"


@dataclass(frozen=True, slots=True)
class SupportStatus:
    supported: bool
    level: ArchitectureSupport
    reason: str | None = None


class RegistryError(ValueError):
    """Base error for target registration and resolution."""


class UnknownTargetError(RegistryError):
    """Raised when a requested target has no registered plugin."""


class UnsupportedTargetError(RegistryError):
    """Raised when a plugin cannot capture from the loaded architecture/config."""


class TargetPlugin(ABC):
    """A target-specific adapter around the shared model forward pass."""

    names: tuple[str, ...]
    static: bool = False
    architecture_support: ArchitectureSupport = ArchitectureSupport.BEST_EFFORT

    def support(self, model: PreTrainedModel, config: TensorSpectraConfig) -> SupportStatus:
        return SupportStatus(supported=True, level=self.architecture_support)

    def forward_kwargs(
        self, selected_names: tuple[str, ...], config: TensorSpectraConfig
    ) -> dict[str, Any]:
        return {}

    def capture_context(
        self,
        model: PreTrainedModel,
        selected_names: tuple[str, ...],
        config: TensorSpectraConfig,
    ) -> AbstractContextManager[Any]:
        return nullcontext(None)

    def validate_input(
        self,
        model: PreTrainedModel,
        input_ids: torch.Tensor,
        config: TensorSpectraConfig,
    ) -> None:
        """Reject an input before allocating capture tensors or running a forward pass."""
        return None

    def extract(
        self,
        output: ModelOutput,
        state: Any,
        model: PreTrainedModel,
        input_ids: torch.Tensor,
        selected_names: tuple[str, ...],
        config: TensorSpectraConfig,
    ) -> dict[str, TargetBundle]:
        """Normalize this plugin's captured tensors after the shared forward."""
        raise NotImplementedError(f"{type(self).__name__} does not implement activation capture")

    def extract_static(
        self,
        model: PreTrainedModel,
        selected_names: tuple[str, ...],
        config: TensorSpectraConfig,
    ) -> dict[str, TargetBundle]:
        """Normalize checkpoint tensors without running a model forward pass."""
        raise NotImplementedError(f"{type(self).__name__} does not implement static capture")

    def calibration_names(
        self, selected_names: tuple[str, ...], config: TensorSpectraConfig
    ) -> tuple[str, ...]:
        """Static targets whose whitening needs inputs captured during a forward pass."""
        return ()

    def calibration_context(
        self,
        model: PreTrainedModel,
        selected_names: tuple[str, ...],
        config: TensorSpectraConfig,
    ) -> AbstractContextManager[Any]:
        """Hooks that record whitening calibration inputs during the forward pass."""
        return nullcontext(None)

    def attach_calibration(
        self,
        bundles: dict[str, TargetBundle],
        state: Any,
        model: PreTrainedModel,
        config: TensorSpectraConfig,
    ) -> dict[str, TargetBundle]:
        """Return ``bundles`` with the calibration inputs captured in ``state`` attached."""
        return bundles


class TargetRegistry:
    def __init__(self) -> None:
        self._plugins: dict[str, TargetPlugin] = {}

    def register(self, plugin: TargetPlugin) -> None:
        if not plugin.names:
            raise RegistryError("a target plugin must declare at least one name")
        if len(plugin.names) != len(set(plugin.names)):
            raise RegistryError("a target plugin must not declare duplicate names")
        duplicates = set(plugin.names).intersection(self._plugins)
        if duplicates:
            names = ", ".join(sorted(duplicates))
            raise RegistryError(f"targets already registered: {names}")
        for name in plugin.names:
            if not name:
                raise RegistryError("target names must not be empty")
            self._plugins[name] = plugin

    def resolve(self, name: str) -> TargetPlugin:
        try:
            return self._plugins[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._plugins)) or "<none>"
            raise UnknownTargetError(
                f"unknown target '{name}'; registered targets: {available}"
            ) from exc

    def support(
        self, name: str, model: PreTrainedModel, config: TensorSpectraConfig
    ) -> SupportStatus:
        return self.resolve(name).support(model, config)

    def validate(
        self,
        names: tuple[str, ...] | list[str],
        model: PreTrainedModel,
        config: TensorSpectraConfig,
    ) -> dict[str, SupportStatus]:
        statuses: dict[str, SupportStatus] = {}
        for name in names:
            status = self.support(name, model, config)
            statuses[name] = status
            if not status.supported:
                reason = status.reason or "no reason supplied by plugin"
                raise UnsupportedTargetError(f"target '{name}' is unsupported: {reason}")
        return statuses

    def plugins_for(
        self, names: tuple[str, ...]
    ) -> tuple[tuple[TargetPlugin, tuple[str, ...]], ...]:
        grouped: dict[TargetPlugin, list[str]] = {}
        for name in names:
            grouped.setdefault(self.resolve(name), []).append(name)
        return tuple((plugin, tuple(selected)) for plugin, selected in grouped.items())

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._plugins))
