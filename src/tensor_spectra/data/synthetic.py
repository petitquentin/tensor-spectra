"""Deterministic exact-length synthetic benchmark modes."""

from __future__ import annotations

import math

import numpy as np
import torch

from tensor_spectra.data.base import BenchmarkAdapter, BenchmarkError, derived_rng
from tensor_spectra.data.records import BenchmarkSample

NATURAL_LENGTH_TOLERANCE = 0.10
_SOURCE_POPULATION = 2**31
_NATURAL_TEXT = """
Scientific instruments are useful when their measurements are explicit and reproducible.
A matrix can reveal structure through its singular values, row norms, and column norms. Long
sequences provide many observations of a model's internal channels, while careful bookkeeping
connects every observation to its source. Deterministic experiments make comparisons meaningful:
the same prompt, checkpoint, environment, and seed should produce the same numerical result.

Language models transform tokens through repeated layers of attention and nonlinear computation.
Keys describe how stored positions may be matched, values carry information retrieved by attention,
and queries express what each new position seeks. Studying these tensors does not alter the model;
it provides a compact empirical view of geometry across heads, layers, and sequence lengths.
"""
_REPEATED_PHRASES = (
    "the quick brown fox crosses the quiet valley",
    "reproducible tensor measurements require explicit metadata",
    "attention keys and values are arranged by token and channel",
    "small deterministic examples make numerical tests trustworthy",
)


def _repeat_to_length(values: list[int], length: int) -> list[int]:
    if not values:
        raise BenchmarkError("tokenizer produced no tokens for synthetic source text")
    repeats = math.ceil(length / len(values))
    return (values * repeats)[:length]


class SyntheticAdapter(BenchmarkAdapter):
    name = "synthetic"

    def _source_indices(self, target_length: int, task: str) -> list[int]:
        rng = derived_rng(
            self.config.seed,
            self.name,
            task,
            self.config.data.synthetic_mode,
            target_length,
            "selection",
        )
        selected = rng.choice(
            _SOURCE_POPULATION,
            size=self.config.data.n_samples,
            replace=False,
        )
        return [int(index) for index in selected]

    def _natural(
        self, target_length: int, source_index: int
    ) -> tuple[list[int], dict[str, object]]:
        base = self.tokenizer.encode(_NATURAL_TEXT, add_special_tokens=False)
        if not base:
            raise BenchmarkError("tokenizer produced no tokens for the natural synthetic corpus")
        if self.config.data.force_exact_length:
            actual_length = target_length
        else:
            lower = max(1, math.ceil(target_length * (1 - NATURAL_LENGTH_TOLERANCE)))
            rng = derived_rng(self.config.seed, self.name, target_length, source_index, "length")
            actual_length = int(rng.integers(lower, target_length + 1))
        start = source_index % len(base)
        circular = _repeat_to_length(base, start + actual_length)
        return circular[start : start + actual_length], {
            "mode": "natural",
            "window_start": start,
            "length_tolerance": NATURAL_LENGTH_TOLERANCE,
        }

    def _repeated(
        self, target_length: int, source_index: int
    ) -> tuple[list[int], dict[str, object]]:
        phrase_index = source_index % len(_REPEATED_PHRASES)
        phrase = _REPEATED_PHRASES[phrase_index]
        tokens = self.tokenizer.encode(phrase, add_special_tokens=False)
        return _repeat_to_length(tokens, target_length), {
            "mode": "repeated",
            "phrase_index": phrase_index,
        }

    def _random(self, target_length: int, source_index: int) -> tuple[list[int], dict[str, object]]:
        special_ids = set(self.tokenizer.all_special_ids)
        candidates = np.asarray(
            [
                token_id
                for token_id in range(self.tokenizer.vocab_size)
                if token_id not in special_ids
            ],
            dtype=np.int64,
        )
        if not len(candidates):
            raise BenchmarkError("tokenizer has no non-special token IDs")
        rng = derived_rng(self.config.seed, self.name, target_length, source_index, "tokens")
        tokens = rng.choice(candidates, size=target_length, replace=True)
        return tokens.tolist(), {"mode": "random"}

    def samples(self, target_length: int, task: str | None = None) -> list[BenchmarkSample]:
        task = self._task(task)
        if target_length <= 0:
            raise BenchmarkError("target_length must be positive")
        generators = {
            "natural": self._natural,
            "repeated": self._repeated,
            "random": self._random,
        }
        generator = generators[self.config.data.synthetic_mode]
        samples: list[BenchmarkSample] = []
        for source_index in self._source_indices(target_length, task):
            token_ids, metadata = generator(target_length, source_index)
            input_ids = torch.tensor([token_ids], dtype=torch.int64)
            samples.append(
                BenchmarkSample(
                    input_ids=input_ids,
                    target_length=target_length,
                    actual_length=input_ids.shape[-1],
                    task=task,
                    source_index=source_index,
                    metadata={"benchmark": self.name, **metadata},
                )
            )
        return samples
