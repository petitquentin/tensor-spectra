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


class RulerAdapter(BenchmarkAdapter):
    name = "ruler"

    def _load(self, target_length: int) -> Any:
        if self.config.data.task not in RULER_TASKS:
            available = ", ".join(sorted(RULER_TASKS))
            raise BenchmarkError(
                f"unknown RULER task '{self.config.data.task}'; available tasks: {available}"
            )
        try:
            length_label = _LENGTH_LABELS[target_length]
        except KeyError as exc:
            available = ", ".join(str(length) for length in sorted(_LENGTH_LABELS))
            raise BenchmarkError(
                f"RULER target length {target_length} is unavailable; choose one of: {available}"
            ) from exc

        from datasets import load_dataset

        config_name = f"{self.config.data.task}_{length_label}"
        return load_dataset(
            RULER_DATASET_ID,
            config_name,
            split="validation",
            revision=RULER_DATASET_REVISION,
        )

    def _tokenize(self, row: dict[str, Any], target_length: int) -> list[int]:
        text = row.get("input") or row.get("prompt")
        if not isinstance(text, str) or not text:
            raise BenchmarkError("RULER row has no non-empty input/prompt field")
        answer_prefix = row.get("answer_prefix", "")
        if isinstance(answer_prefix, str):
            text += answer_prefix
        token_ids = self.tokenizer.encode(text, add_special_tokens=True)
        token_ids = token_ids[:target_length]
        if self.config.data.force_exact_length and len(token_ids) < target_length:
            token_ids.extend([_pad_token_id(self.tokenizer)] * (target_length - len(token_ids)))
        if not token_ids:
            raise BenchmarkError("tokenizer produced no tokens for a RULER row")
        return token_ids

    def samples(self, target_length: int) -> list[BenchmarkSample]:
        dataset = self._load(target_length)
        if self.config.data.n_samples > len(dataset):
            raise BenchmarkError(
                f"requested {self.config.data.n_samples} samples from a RULER split "
                f"containing only {len(dataset)} rows"
            )
        rng = derived_rng(
            self.config.seed,
            self.name,
            self.config.data.task,
            target_length,
            "selection",
        )
        indices = rng.choice(len(dataset), size=self.config.data.n_samples, replace=False)
        config_name = f"{self.config.data.task}_{_LENGTH_LABELS[target_length]}"
        samples: list[BenchmarkSample] = []
        for selected_index in indices:
            source_index = int(selected_index)
            row = dict(dataset[source_index])
            token_ids = self._tokenize(row, target_length)
            input_ids = torch.tensor([token_ids], dtype=torch.int64)
            samples.append(
                BenchmarkSample(
                    input_ids=input_ids,
                    target_length=target_length,
                    actual_length=input_ids.shape[-1],
                    task=self.config.data.task,
                    source_index=source_index,
                    metadata={
                        "benchmark": self.name,
                        "dataset_id": RULER_DATASET_ID,
                        "dataset_revision": RULER_DATASET_REVISION,
                        "dataset_config": config_name,
                        "row_index": row.get("index"),
                        "outputs": row.get("outputs"),
                    },
                )
            )
        return samples
