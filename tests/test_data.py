from pathlib import Path
from typing import ClassVar

import pytest
import torch

from tensor_spectra.config import ConfigError, TensorSpectraConfig, load_config
from tensor_spectra.data import (
    NATURAL_LENGTH_TOLERANCE,
    BenchmarkRegistry,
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


def test_unimplemented_benchmark_is_rejected_by_config_and_registry() -> None:
    # No LongBench adapter exists, so the configuration does not accept it.
    with pytest.raises(ConfigError, match="'ruler' or 'synthetic'"):
        load_config(CONFIG_PATH, overrides=["--data.benchmark", "longbench"])

    # A registry without the configured adapter names the ones it has.
    config = load_config(CONFIG_PATH)
    registry = BenchmarkRegistry()
    registry.register("ruler", RulerAdapter)
    with pytest.raises(UnknownBenchmarkError, match="'synthetic'; registered benchmarks: ruler"):
        build_benchmark_adapter(config, ToyTokenizer(), registry=registry)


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
    monkeypatch.setattr(adapter, "_load", lambda target_length, task: rows)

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


def test_truncation_modes_keep_the_leading_special_tokens() -> None:
    from tensor_spectra.data.ruler import truncate_tokens

    tokens = [1, *range(10, 30)]  # BOS then 20 tokens
    assert truncate_tokens(tokens, 30, "middle", {0, 1}) == tokens
    assert truncate_tokens(tokens, 7, "end", {0, 1}) == [1, 10, 11, 12, 13, 14, 15]
    assert truncate_tokens(tokens, 7, "start", {0, 1}) == [1, 24, 25, 26, 27, 28, 29]
    assert truncate_tokens(tokens, 7, "middle", {0, 1}) == [1, 10, 11, 12, 27, 28, 29]
    assert truncate_tokens(tokens, 6, "middle", {0, 1}) == [1, 10, 11, 12, 28, 29]


def test_several_ruler_tasks_draw_the_rows_of_single_task_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = {
        task: [
            {"input": f"{task} context {index} " * 6 + "question?", "index": index}
            for index in range(20)
        ]
        for task in ("niah_single_1", "vt")
    }

    def adapter_for(task: str | list[str]) -> RulerAdapter:
        config = load_config(CONFIG_PATH)
        config.data.benchmark = "ruler"
        config.data.task = task
        config.data.n_samples = 3
        config.data.sequence_lengths = [4096]
        config.data.truncation = "middle"
        adapter = RulerAdapter(config, ToyTokenizer())
        monkeypatch.setattr(adapter, "_load", lambda target_length, task: rows[task])
        return adapter

    both = adapter_for(["niah_single_1", "vt"])
    mixed = [sample for task in ("niah_single_1", "vt") for sample in both.samples(4096, task)]
    assert [sample.task for sample in mixed] == ["niah_single_1"] * 3 + ["vt"] * 3
    for task in ("niah_single_1", "vt"):
        alone = adapter_for(task).samples(4096)
        assert [item.source_index for item in alone] == [
            item.source_index for item in mixed if item.task == task
        ]

    short = adapter_for("vt")
    # A prompt longer than the target is cut in the middle: BOS, start and question kept.
    sample = short.samples(4096)[0]
    assert sample.metadata["truncated_tokens"] == 0
    token_ids, tokenized_length = short._tokenize(rows["vt"][0], 40)
    assert len(token_ids) == 40 and tokenized_length > 40
    assert token_ids[0] == 1
    assert token_ids[-9:] == ToyTokenizer().encode("question?", add_special_tokens=False)


def test_duplicate_tasks_are_refused() -> None:
    from tensor_spectra.config import ConfigError

    with pytest.raises(ConfigError, match="must not contain duplicates"):
        load_config(CONFIG_PATH, ["--data.task", "[a, a]"])
