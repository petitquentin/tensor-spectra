"""Per-sample checkpoints and --resume behavior of the end-to-end pipeline."""

from __future__ import annotations

import pytest
import torch

from golden.harness import diff, normalize
from tensor_spectra.config import load_config
from tensor_spectra.logging import read
from tensor_spectra.pipeline import run as pipeline_run
from tensor_spectra.pipeline.checkpoint import CheckpointStore, SampleCheckpoint

CONFIG_PATH = "tests/configs/tiny.yaml"


def _config(output_dir: str, run_name: str, *extra: str):
    return load_config(
        CONFIG_PATH,
        [
            "--output.dir",
            output_dir,
            "--run_name",
            run_name,
            "--output.save_sidecar_npz",
            "false",
            "--data.sequence_lengths",
            "[8]",
            "--data.n_samples",
            "3",
            *extra,
        ],
    )


def _counting(calls: list[int], capture):
    def wrapper(*args, **kwargs):
        calls.append(1)
        return capture(*args, **kwargs)

    return wrapper


def test_interrupted_run_resumes_from_checkpoints(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    reference = pipeline_run.run_pipeline(_config(str(tmp_path / "a"), "run"))

    config = _config(str(tmp_path / "b"), "run")
    original_capture = pipeline_run.capture_targets
    calls: list[int] = []

    def interrupt_third_sample(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return original_capture(*args, **kwargs)

    monkeypatch.setattr(pipeline_run, "capture_targets", interrupt_third_sample)
    with pytest.raises(KeyboardInterrupt):
        pipeline_run.run_pipeline(config)
    store = CheckpointStore(config)
    assert sorted(path.name for path in store.directory.iterdir()) == [
        "sample-000000.pt",
        "sample-000001.pt",
    ]

    calls.clear()
    monkeypatch.setattr(pipeline_run, "capture_targets", _counting(calls, original_capture))
    resumed = pipeline_run.run_pipeline(config, resume=True)
    assert len(calls) == 1  # only the missing third sample is captured again
    assert resumed.successful_sample_count == reference.successful_sample_count == 3
    assert not store.directory.exists()

    expected, actual = read(reference.output_path), read(resumed.output_path)
    assert diff(normalize(expected["samples"]), normalize(actual["samples"])) == []
    assert diff(normalize(expected["aggregates"]), normalize(actual["aggregates"])) == []


def test_run_without_resume_discards_stale_checkpoints(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    config = _config(str(tmp_path), "run")
    store = CheckpointStore(config)
    store.save(SampleCheckpoint(0, {"bogus": {}}, 0, [], []))
    calls: list[int] = []
    original_capture = pipeline_run.capture_targets
    monkeypatch.setattr(pipeline_run, "capture_targets", _counting(calls, original_capture))
    outcome = pipeline_run.run_pipeline(config)
    assert len(calls) == 3
    assert "bogus" not in read(outcome.output_path)["samples"][0]["targets"]


def test_checkpoints_from_another_configuration_are_ignored(tmp_path) -> None:
    first = _config(str(tmp_path), "run")
    second = _config(str(tmp_path), "run", "--seed", "8")
    CheckpointStore(first).save(
        SampleCheckpoint(0, {"kv_cache.K": {"value": torch.ones(2)}}, 4, [], ["kv_cache.K"])
    )
    restored = CheckpointStore(first).load(0)
    assert restored is not None
    assert torch.equal(restored.analysis["kv_cache.K"]["value"], torch.ones(2))
    assert CheckpointStore(second).load(0) is None


def test_corrupt_checkpoint_is_ignored(tmp_path) -> None:
    config = _config(str(tmp_path), "run")
    store = CheckpointStore(config)
    store.directory.mkdir(parents=True)
    (store.directory / "sample-000000.pt").write_bytes(b"not a checkpoint")
    assert store.load(0) is None


def test_checkpoint_round_trips_a_full_analysis(tmp_path) -> None:
    from tensor_spectra.analysis import analyze_target
    from tensor_spectra.testing import ALL_TARGETS, synthetic_bundles

    config = _config(
        str(tmp_path),
        "run",
        "--targets.selected",
        "[" + ", ".join(ALL_TARGETS) + "]",
        "--analysis.compute_singular_vectors",
        "true",
        "--analysis.per_row_value_stats",
        "true",
        "--cross_layer.measures",
        "[cka, principal_angles, spectral_divergence, procrustes, raw]",
    )
    analysis = {
        name: analyze_target(bundle, config)
        for name, bundle in synthetic_bundles("golden", targets=ALL_TARGETS).items()
    }
    store = CheckpointStore(config)
    store.save(SampleCheckpoint(0, analysis, 7, [{"error": "x"}], list(analysis)))
    restored = store.load(0)
    assert restored is not None
    assert restored.matrix_count == 7
    assert diff(normalize(analysis), normalize(restored.analysis)) == []


def test_failing_target_keeps_the_rest_of_its_sample_and_is_recaptured_on_resume(
    tmp_path, monkeypatch
) -> None:
    from tensor_spectra.extraction.targets.queries import QueriesPlugin

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    selected = ("--targets.selected", "[kv_cache.K, kv_cache.V, queries.Q]")
    reference = pipeline_run.run_pipeline(_config(str(tmp_path / "a"), "run", *selected))

    config = _config(str(tmp_path / "b"), "run", *selected)
    original_extract = QueriesPlugin.extract
    extractions: list[int] = []

    def fail_second_sample(self, *args, **kwargs):
        extractions.append(1)
        if len(extractions) == 2:
            raise torch.OutOfMemoryError("simulated")
        return original_extract(self, *args, **kwargs)

    def interrupted_write(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(QueriesPlugin, "extract", fail_second_sample)
    monkeypatch.setattr(pipeline_run, "write_many", interrupted_write)
    with pytest.raises(KeyboardInterrupt):
        pipeline_run.run_pipeline(config)
    # The partially failed sample is not checkpointed, so a resumed run captures it again.
    store = CheckpointStore(config)
    assert sorted(path.name for path in store.directory.iterdir()) == [
        "sample-000000.pt",
        "sample-000002.pt",
    ]

    monkeypatch.undo()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(QueriesPlugin, "extract", fail_second_sample)
    extractions.clear()
    partial = pipeline_run.run_pipeline(_config(str(tmp_path / "c"), "run", *selected))
    document = read(partial.output_path)
    assert partial.successful_sample_count == 3
    assert document["failures"] == [
        {
            "sample_id": 1,
            "target": "queries.Q",
            "stage": "extraction",
            "error": "OutOfMemoryError: simulated",
        }
    ]
    assert [sorted(sample["targets"]) for sample in document["samples"]] == [
        ["kv_cache.K", "kv_cache.V", "queries.Q"],
        ["kv_cache.K", "kv_cache.V"],
        ["kv_cache.K", "kv_cache.V", "queries.Q"],
    ]
    expected = read(reference.output_path)["samples"][1]["targets"]
    assert (
        diff(
            normalize(expected["kv_cache.K"]),
            normalize(document["samples"][1]["targets"]["kv_cache.K"]),
        )
        == []
    )

    monkeypatch.undo()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    calls: list[int] = []
    monkeypatch.setattr(
        pipeline_run, "capture_targets", _counting(calls, pipeline_run.capture_targets)
    )
    resumed = pipeline_run.run_pipeline(config, resume=True)
    assert len(calls) == 1
    resumed_document = read(resumed.output_path)
    assert resumed_document["failures"] == []
    assert (
        diff(
            normalize(read(reference.output_path)["samples"]),
            normalize(resumed_document["samples"]),
        )
        == []
    )


def test_static_target_failing_with_the_first_sample_is_retried_once(tmp_path, monkeypatch) -> None:
    from tensor_spectra.extraction.targets.weights import WeightsPlugin

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    original = WeightsPlugin.extract_static
    calls: list[int] = []

    def fail_first(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("weights unavailable")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(WeightsPlugin, "extract_static", fail_first)
    config = _config(str(tmp_path), "run", "--targets.selected", "[kv_cache.K, weights.q_proj]")
    outcome = pipeline_run.run_pipeline(config)
    document = read(outcome.output_path)

    assert len(calls) == 2  # failed with sample 0, captured with sample 1, never again
    assert outcome.successful_sample_count == 3
    assert set(document["model_level"]["targets"]) == {"weights.q_proj"}
    assert document["failures"] == [
        {
            "sample_id": 0,
            "target": "weights.q_proj",
            "stage": "extraction",
            "error": "RuntimeError: weights unavailable",
        }
    ]


def test_whitening_records_its_calibration_sample(tmp_path, monkeypatch) -> None:
    from tensor_spectra.extraction.targets.weights import WeightsPlugin

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    original = WeightsPlugin.extract_static
    calls: list[int] = []

    def fail_first(self, *args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("weights unavailable")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(WeightsPlugin, "extract_static", fail_first)
    config = _config(
        str(tmp_path),
        "run",
        "--targets.selected",
        "[kv_cache.K, queries.Q, weights.q_proj]",
        "--approximation.low_rank.whiten",
        "true",
    )
    document = read(pipeline_run.run_pipeline(config).output_path)

    def described(sample):
        keys = ("sample_id", "task", "source_index", "sequence_length", "token_length_actual")
        return {key: sample[key] for key in keys}

    # The weights failed with sample 0: their calibration inputs come from sample 1.
    weights = document["model_level"]["targets"]["weights.q_proj"]
    whitening = weights["approximation"]["low_rank"]["whitening"]
    assert whitening["source"] == "inputs"
    assert whitening["calibration_sample"] == described(document["samples"][1])
    # Activation targets are calibrated by the sample that holds them.
    for sample in document["samples"]:
        key_whitening = sample["targets"]["kv_cache.K"]["approximation"]["low_rank"]["whitening"]
        assert key_whitening["calibration_sample"] == described(sample)


def test_model_only_whitening_records_the_sample_read_for_calibration(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    config = _config(
        str(tmp_path),
        "run",
        "--targets.selected",
        "[weights.q_proj]",
        "--approximation.low_rank.whiten",
        "true",
    )
    document = read(pipeline_run.run_pipeline(config).output_path)

    assert document["samples"] == []
    whitening = document["model_level"]["targets"]["weights.q_proj"]["approximation"]["low_rank"][
        "whitening"
    ]
    calibration = whitening["calibration_sample"]
    assert calibration["sample_id"] is None  # read for calibration only, not analyzed
    assert calibration["task"] == "repeated-tokens"
    assert calibration["sequence_length"] == 8
    assert calibration["token_length_actual"] == 8
    assert isinstance(calibration["source_index"], int)


def test_failing_attention_aware_analysis_is_recorded_not_raised(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    def broken(*_args, **_kwargs):
        raise ValueError("bad layers")

    monkeypatch.setattr(pipeline_run, "attach_attention_aware", broken)
    outcome = pipeline_run.run_pipeline(_config(str(tmp_path), "run"))
    document = read(outcome.output_path)
    assert outcome.successful_sample_count == 3
    assert {(f["sample_id"], f["target"], f["stage"]) for f in document["failures"]} == {
        (sample_id, None, "attention_aware") for sample_id in range(3)
    }
