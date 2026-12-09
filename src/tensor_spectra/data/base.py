"""Benchmark adapter interface, deterministic RNG derivation, and registry."""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Protocol

import numpy as np

from tensor_spectra.config import TensorSpectraConfig
from tensor_spectra.data.records import BenchmarkSample


class TokenizerLike(Protocol):
    vocab_size: int
    all_special_ids: list[int]
    pad_token_id: int | None
    eos_token_id: int | None

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]: ...


class BenchmarkError(ValueError):
    """Base error for benchmark selection and sample generation."""


class UnknownBenchmarkError(BenchmarkError):
    """Raised when no adapter is registered for a configured benchmark."""


def derived_rng(seed: int, *components: object) -> np.random.Generator:
    """Derive an order-independent RNG stream from stable run coordinates."""
    payload = "\0".join([str(seed), *(str(component) for component in components)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "big"))


class BenchmarkAdapter(ABC):
    name: str

    def __init__(self, config: TensorSpectraConfig, tokenizer: TokenizerLike) -> None:
        self.config = config
        self.tokenizer = tokenizer

    @abstractmethod
    def samples(self, target_length: int, task: str | None = None) -> list[BenchmarkSample]:
        """Return exactly ``config.data.n_samples`` records for one task and target length.

        ``task`` defaults to the first configured task.
        """

    def _task(self, task: str | None) -> str:
        return task if task is not None else self.config.data.tasks[0]


AdapterFactory = Callable[[TensorSpectraConfig, TokenizerLike], BenchmarkAdapter]


class BenchmarkRegistry:
    def __init__(self) -> None:
        self._factories: dict[str, AdapterFactory] = {}

    def register(self, name: str, factory: AdapterFactory) -> None:
        if not name:
            raise BenchmarkError("benchmark adapter names must not be empty")
        if name in self._factories:
            raise BenchmarkError(f"benchmark adapter '{name}' is already registered")
        self._factories[name] = factory

    def create(
        self, name: str, config: TensorSpectraConfig, tokenizer: TokenizerLike
    ) -> BenchmarkAdapter:
        try:
            factory = self._factories[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._factories)) or "<none>"
            raise UnknownBenchmarkError(
                f"unknown benchmark '{name}'; registered benchmarks: {available}"
            ) from exc
        return factory(config, tokenizer)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._factories))


def is_static_only(config: TensorSpectraConfig) -> bool:
    """Return whether every selected target is input-independent."""
    return all(target.startswith("weights.") for target in config.targets.selected)
