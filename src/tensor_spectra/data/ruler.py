"""Pinned adapter for a pre-generated RULER long-context dataset."""

from __future__ import annotations

from typing import Any

import torch

from tensor_spectra.data.base import BenchmarkAdapter, BenchmarkError, derived_rng
from tensor_spectra.data.records import BenchmarkSample

RULER_DATASET_ID = "self-long/RULER-llama3-1M"
RULER_DATASET_REVISION = "830b270b18679614f5c7581ed0c4d26eae876583"
RULER_TASKS = {
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multiquery",
    "niah_multivalue",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "fwe",
    "cwe",
    "vt",
    "qa_1",
    "qa_2",
}
_LENGTH_LABELS = {
    4096: "4k",
    8192: "8k",
    16384: "16k",
    32768: "32k",
    65536: "64k",
    131072: "128k",
    262144: "256k",
    524288: "512k",
    1048576: "1M",
}


def _pad_token_id(tokenizer: Any) -> int:
    for value in (tokenizer.pad_token_id, tokenizer.eos_token_id, 0):
        if isinstance(value, int) and value >= 0:
            return value
    return 0


def _leading_special_count(token_ids: list[int], special_ids: set[int]) -> int:
    count = 0
    while count < len(token_ids) and token_ids[count] in special_ids:
        count += 1
    return count


def truncate_tokens(
    token_ids: list[int], target_length: int, mode: str, special_ids: set[int]
) -> list[int]:
    """Shorten ``token_ids`` to ``target_length`` by removing tokens at the ``mode`` position.

    ``end`` keeps the first tokens. ``middle`` and ``start`` keep the leading special tokens
    (BOS) and then, respectively, the first and last halves of the remaining budget (the
    instructions and the question of a long-context prompt) or only its last tokens.
    """
    if len(token_ids) <= target_length:
        return list(token_ids)
    if mode == "end":
        return token_ids[:target_length]
    if mode not in {"middle", "start"}:
        raise BenchmarkError(f"unknown truncation mode '{mode}'")
    prefix = min(_leading_special_count(token_ids, special_ids), target_length - 1)
    budget = target_length - prefix
    body = token_ids[prefix:]
    if mode == "start":
        kept = body[-budget:]
    else:
        head = (budget + 1) // 2
        tail = budget - head
        kept = body[:head] + (body[-tail:] if tail else [])
    return token_ids[:prefix] + kept


class RulerAdapter(BenchmarkAdapter):
    name = "ruler"

    def _load(self, target_length: int, task: str) -> Any:
        if task not in RULER_TASKS:
            available = ", ".join(sorted(RULER_TASKS))
            raise BenchmarkError(f"unknown RULER task '{task}'; available tasks: {available}")
        try:
            length_label = _LENGTH_LABELS[target_length]
        except KeyError as exc:
            available = ", ".join(str(length) for length in sorted(_LENGTH_LABELS))
            raise BenchmarkError(
                f"RULER target length {target_length} is unavailable; choose one of: {available}"
            ) from exc

        from datasets import load_dataset

        config_name = f"{task}_{length_label}"
        return load_dataset(
            RULER_DATASET_ID,
            config_name,
            split="validation",
            revision=RULER_DATASET_REVISION,
        )

    def _tokenize(self, row: dict[str, Any], target_length: int) -> tuple[list[int], int]:
        """Token IDs of one row at ``target_length``, and the length before truncation."""
        text = row.get("input") or row.get("prompt")
        if not isinstance(text, str) or not text:
            raise BenchmarkError("RULER row has no non-empty input/prompt field")
        answer_prefix = row.get("answer_prefix", "")
        if isinstance(answer_prefix, str):
            text += answer_prefix
        token_ids = self.tokenizer.encode(text, add_special_tokens=True)
        tokenized_length = len(token_ids)
        token_ids = truncate_tokens(
            token_ids,
            target_length,
            self.config.data.truncation,
            set(getattr(self.tokenizer, "all_special_ids", []) or []),
        )
        if self.config.data.force_exact_length and len(token_ids) < target_length:
            token_ids.extend([_pad_token_id(self.tokenizer)] * (target_length - len(token_ids)))
        if not token_ids:
            raise BenchmarkError("tokenizer produced no tokens for a RULER row")
        return token_ids, tokenized_length

    def samples(self, target_length: int, task: str | None = None) -> list[BenchmarkSample]:
        task = self._task(task)
        dataset = self._load(target_length, task)
        if self.config.data.n_samples > len(dataset):
            raise BenchmarkError(
                f"requested {self.config.data.n_samples} samples from a RULER split "
                f"containing only {len(dataset)} rows"
            )
        rng = derived_rng(self.config.seed, self.name, task, target_length, "selection")
        indices = rng.choice(len(dataset), size=self.config.data.n_samples, replace=False)
        config_name = f"{task}_{_LENGTH_LABELS[target_length]}"
        samples: list[BenchmarkSample] = []
        for selected_index in indices:
            source_index = int(selected_index)
            row = dict(dataset[source_index])
            token_ids, tokenized_length = self._tokenize(row, target_length)
            input_ids = torch.tensor([token_ids], dtype=torch.int64)
            samples.append(
                BenchmarkSample(
                    input_ids=input_ids,
                    target_length=target_length,
                    actual_length=input_ids.shape[-1],
                    task=task,
                    source_index=source_index,
                    metadata={
                        "benchmark": self.name,
                        "dataset_id": RULER_DATASET_ID,
                        "dataset_revision": RULER_DATASET_REVISION,
                        "dataset_config": config_name,
                        "row_index": row.get("index"),
                        "outputs": row.get("outputs"),
                        "tokenized_length": tokenized_length,
                        "truncated_tokens": max(0, tokenized_length - target_length),
                        "truncation": self.config.data.truncation,
                    },
                )
            )
        return samples
