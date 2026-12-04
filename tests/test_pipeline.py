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
