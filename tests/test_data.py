from pathlib import Path
from typing import ClassVar

import pytest
import torch

from tensor_spectra.config import TensorSpectraConfig, load_config
from tensor_spectra.data import (
    NATURAL_LENGTH_TOLERANCE,
    BenchmarkSample,
    RulerAdapter,
    SyntheticAdapter,
    UnknownBenchmarkError,
    build_benchmark_adapter,
    load_benchmark_samples,
)

CONFIG_PATH = Path(__file__).parent / "configs" / "tiny.yaml"


class ToyTokenizer:
    vocab_size = 256
    all_special_ids: ClassVar[list[int]] = [0, 1]
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, *, add_special_tokens: bool = True) -> list[int]:
        tokens = [2 + (ord(character) % 254) for character in text]
        return [1, *tokens] if add_special_tokens else tokens


def synthetic_config(mode: str, *, exact: bool = True) -> TensorSpectraConfig:
    config = load_config(CONFIG_PATH)
    config.data.benchmark = "synthetic"
    config.data.synthetic_mode = mode  # type: ignore[assignment]
    config.data.force_exact_length = exact
    config.data.n_samples = 5
    config.data.sequence_lengths = [37]
    return config


@pytest.mark.parametrize("mode", ["natural", "repeated", "random"])
def test_synthetic_force_exact_length_and_sample_count(mode: str) -> None:
    config = synthetic_config(mode)
    samples = SyntheticAdapter(config, ToyTokenizer()).samples(37)

    assert len(samples) == config.data.n_samples
    assert all(sample.target_length == 37 for sample in samples)
    assert all(sample.actual_length == 37 for sample in samples)
    assert all(sample.input_ids.shape == (1, 37) for sample in samples)
    assert all(sample.input_ids.dtype == torch.int64 for sample in samples)
    assert all(sample.metadata["mode"] == mode for sample in samples)


def test_synthetic_natural_length_stays_within_documented_tolerance() -> None:
    config = synthetic_config("natural", exact=False)
    target_length = 100
    samples = SyntheticAdapter(config, ToyTokenizer()).samples(target_length)

    lower_bound = target_length * (1 - NATURAL_LENGTH_TOLERANCE)
    assert all(lower_bound <= sample.actual_length <= target_length for sample in samples)


@pytest.mark.parametrize("mode", ["natural", "repeated", "random"])
def test_synthetic_selection_and_tokens_are_deterministic(mode: str) -> None:
    config = synthetic_config(mode)
    first = SyntheticAdapter(config, ToyTokenizer()).samples(37)
    second = SyntheticAdapter(config, ToyTokenizer()).samples(37)

    assert [sample.source_index for sample in first] == [sample.source_index for sample in second]
    for first_sample, second_sample in zip(first, second, strict=True):
        torch.testing.assert_close(
            first_sample.input_ids,
            second_sample.input_ids,
            rtol=0,
            atol=0,
        )


def test_length_sweep_materializes_n_samples_per_length() -> None:
    config = synthetic_config("repeated")
    config.data.n_samples = 3
    config.data.sequence_lengths = [8, 16]

    samples = load_benchmark_samples(config, ToyTokenizer())

    assert len(samples) == 6
    assert [sample.target_length for sample in samples] == [8, 8, 8, 16, 16, 16]


def test_static_only_run_bypasses_tokenizer_and_adapter() -> None:
    config = load_config(CONFIG_PATH)
    config.targets.selected = ["weights.q_proj"]

    assert build_benchmark_adapter(config, None) is None
    assert load_benchmark_samples(config, None) == []


def test_unimplemented_configured_benchmark_has_clear_error() -> None:
    config = load_config(CONFIG_PATH)
    config.data.benchmark = "longbench"

    with pytest.raises(UnknownBenchmarkError, match="registered benchmarks: ruler, synthetic"):
        build_benchmark_adapter(config, ToyTokenizer())


def test_benchmark_sample_validates_actual_length() -> None:
    with pytest.raises(ValueError, match="actual_length"):
        BenchmarkSample(
            input_ids=torch.ones((1, 4), dtype=torch.int64),
            target_length=4,
            actual_length=3,
            task="test",
            source_index=0,
            metadata={},
        )


def test_ruler_adapter_selection_is_deterministic_with_fixture_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [
        {"input": f"RULER row {index}", "outputs": [str(index)], "index": index}
        for index in range(20)
    ]
    config = load_config(CONFIG_PATH)
    config.data.benchmark = "ruler"
    config.data.task = "niah_single_1"
    config.data.n_samples = 4
    config.data.force_exact_length = True
    adapter = RulerAdapter(config, ToyTokenizer())
    monkeypatch.setattr(adapter, "_load", lambda target_length: rows)

    first = adapter.samples(4096)
    second = adapter.samples(4096)

    assert len(first) == 4
    assert [sample.source_index for sample in first] == [sample.source_index for sample in second]
    assert all(sample.actual_length == 4096 for sample in first)
    assert all(sample.metadata["dataset_config"] == "niah_single_1_4k" for sample in first)


@pytest.mark.slow
def test_real_ruler_adapter_loads_task_length_and_is_reproducible() -> None:
    config = load_config(CONFIG_PATH)
    config.data.benchmark = "ruler"
    config.data.task = "niah_single_1"
    config.data.n_samples = 1
    config.data.force_exact_length = True
    adapter = RulerAdapter(config, ToyTokenizer())

    first = adapter.samples(4096)
    second = adapter.samples(4096)

    assert len(first) == len(second) == 1
    assert first[0].actual_length == second[0].actual_length == 4096
    assert first[0].source_index == second[0].source_index
    torch.testing.assert_close(first[0].input_ids, second[0].input_ids, rtol=0, atol=0)
