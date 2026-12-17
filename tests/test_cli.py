from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tensor_spectra.cli import runner
from tensor_spectra.config import TensorSpectraConfig, config_hash, load_config
from tensor_spectra.data import BenchmarkSample
from tensor_spectra.logging import read, validate_document
from tensor_spectra.pipeline import run as pipeline_run

CONFIG_PATH = "tests/configs/tiny.yaml"


def _base_overrides(output_dir: str, run_name: str) -> list[str]:
    return [
        "--output.dir",
        output_dir,
        "--run_name",
        run_name,
        "--output.save_sidecar_npz",
        "false",
        "--data.sequence_lengths",
        "[8]",
        "--data.n_samples",
        "1",
    ]


def test_end_to_end_reproducibility_override_and_skip_existing(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_HOME", "/tmp/tensor_spectra-hf")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    output_dir = str(tmp_path)

    false_a = [
        *_base_overrides(output_dir, "false-a"),
        "--analysis.compute_singular_vectors",
        "false",
    ]
    false_b = [
        *_base_overrides(output_dir, "false-b"),
        "--analysis.compute_singular_vectors",
        "false",
    ]
    true_run = [
        *_base_overrides(output_dir, "vectors-enabled"),
        "--analysis.compute_singular_vectors",
        "true",
    ]

    assert runner.main(["run", "--config", CONFIG_PATH, *false_a]) == 0
    assert runner.main(["run", "--config", CONFIG_PATH, *false_b]) == 0
    assert runner.main(["run", "--config", CONFIG_PATH, *true_run]) == 0

    document_a = read(tmp_path / "false-a" / "result.json")
    document_b = read(tmp_path / "false-b" / "result.json")
    document_true = read(tmp_path / "vectors-enabled" / "result.json")
    validate_document(document_a)
    assert document_a["samples"] == document_b["samples"]
    assert document_a["aggregates"] == document_b["aggregates"]
    assert (
        document_a["samples"][0]["targets"]["kv_cache.K"]["cross_unit_principal_angles"]["enabled"]
        is False
    )
    assert (
        document_true["samples"][0]["targets"]["kv_cache.K"]["cross_unit_principal_angles"][
            "enabled"
        ]
        is True
    )

    config = load_config(CONFIG_PATH, false_a)
    monkeypatch.setattr(
        pipeline_run,
        "load_model_and_tokenizer",
        lambda _config: (_ for _ in ()).throw(AssertionError("model must not load")),
    )
    outcome = pipeline_run.run_pipeline(config, skip_existing=True)
    assert outcome.skipped is True


def test_end_to_end_rope_comparison_reaches_samples_and_aggregates(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_HOME", "/tmp/tensor_spectra-hf")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    overrides = [
        *_base_overrides(str(tmp_path), "rope"),
        "--targets.kv_cache.source",
        "hooks",
        "--targets.kv_cache.rope",
        "pre",
        "--analysis.rope_comparison",
        "true",
    ]
    assert runner.main(["run", "--config", CONFIG_PATH, *overrides]) == 0

    document = read(tmp_path / "rope" / "result.json")
    validate_document(document)
    targets = document["samples"][0]["targets"]
    comparison = targets["kv_cache.K"]["rope_comparison"]
    assert comparison["enabled"] is True
    assert comparison["records"][0]["pre"]["norms"]["frobenius"] == pytest.approx(
        comparison["records"][0]["post"]["norms"]["frobenius"], rel=1e-5
    )
    assert "rope_comparison" not in targets["kv_cache.V"]
    aggregate = document["aggregates"]["per_target"]["kv_cache.K"]["rope_comparison"]
    assert aggregate["sample_count"] == 1
    assert aggregate["post"]["rank.stable"]["count"] == 1


def test_malformed_sample_is_recorded_and_run_continues(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_HOME", "/tmp/tensor_spectra-hf")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    overrides = _base_overrides(str(tmp_path), "fault-tolerant")
    config = load_config(CONFIG_PATH, overrides)
    valid = BenchmarkSample(
        input_ids=torch.tensor([[1, 2, 3, 4]], dtype=torch.int64),
        target_length=4,
        actual_length=4,
        task="injected",
        source_index=1,
        metadata={"kind": "valid"},
    )
    malformed = SimpleNamespace(input_ids="not-a-tensor")
    monkeypatch.setattr(pipeline_run, "load_benchmark_samples", lambda *_args: [malformed, valid])

    outcome = pipeline_run.run_pipeline(config)
    document = read(outcome.output_path)

    assert outcome.successful_sample_count == 1
    assert outcome.failure_count == len(config.targets.selected)
    assert len(document["samples"]) == 1
    assert {failure["target"] for failure in document["failures"]} == set(config.targets.selected)
    assert document["aggregates"]["run_summary"]["failure_count"] == 2
    assert document["aggregates"]["run_summary"]["failed_sample_count"] == 1


def test_dry_run_reports_grid_and_does_not_load_data_or_analyze(monkeypatch) -> None:
    monkeypatch.setenv("HF_HOME", "/tmp/tensor_spectra-hf")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    config = load_config(CONFIG_PATH)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("dry-run must not load samples, extract tensors, or analyze")

    monkeypatch.setattr(pipeline_run, "load_benchmark_samples", forbidden)
    monkeypatch.setattr(pipeline_run, "capture_targets", forbidden)
    monkeypatch.setattr(pipeline_run, "analyze_target", forbidden)

    plan = pipeline_run.dry_run_plan(config)

    expected_count = (
        len(config.targets.selected) * len(config.data.sequence_lengths) * config.data.n_samples
    )
    assert plan["grid_count"] == expected_count
    assert plan["all_targets_supported"] is True
    assert all(entry["architecture_support"]["supported"] for entry in plan["grid"])
    assert {
        (entry["target"], entry["task"], entry["sequence_length"], entry["sample"])
        for entry in plan["grid"]
    } == {
        (target, config.data.task, length, sample)
        for target in config.targets.selected
        for length in config.data.sequence_lengths
        for sample in range(config.data.n_samples)
    }


@pytest.mark.parametrize("model_option", ["--model", "--model.hf_id"])
@pytest.mark.parametrize("with_config", [False, True])
@pytest.mark.parametrize(
    "revision_args",
    [[], ["--revision", "b" * 40], ["--model.revision=" + "b" * 40], ["--revision=release"]],
)
def test_cli_selects_model_and_revision(
    monkeypatch, model_option, with_config, revision_args
) -> None:
    hub_info = Mock(return_value=SimpleNamespace(sha="b" * 40))
    monkeypatch.setattr("tensor_spectra.config.io.HfApi.model_info", hub_info)
    run = Mock()
    monkeypatch.setattr(runner, "run_pipeline", run)
    config_args = ["--config", CONFIG_PATH] if with_config else []

    assert (
        runner.main(
            [
                "run",
                *config_args,
                f"{model_option}=other/model",
                *revision_args,
                "--model.dtype",
                "float32",
                "--data.sequence_lengths",
                "[8]",
            ]
        )
        == 0
    )

    config = run.call_args.args[0]
    assert config.model.hf_id == "other/model"
    assert config.model.revision == "b" * 40
    assert config.model.dtype == "float32"
    assert config.data.sequence_lengths == [8]
    if not revision_args:
        hub_info.assert_called_once_with("other/model", revision="main")
    elif revision_args == ["--revision=release"]:
        hub_info.assert_called_once_with("other/model", revision="release")
    else:
        hub_info.assert_not_called()


def test_model_only_run_records_resolved_revision_and_hash(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    pinned = load_config(CONFIG_PATH).model
    hub_info = Mock(return_value=SimpleNamespace(sha=pinned.revision))
    monkeypatch.setattr("tensor_spectra.config.io.HfApi.model_info", hub_info)

    assert (
        runner.main(
            [
                "run",
                "--model",
                pinned.hf_id,
                "--model.dtype=float32",
                "--model.device_map=cpu",
                *_base_overrides(str(tmp_path), "model-only"),
            ]
        )
        == 0
    )

    document = read(tmp_path / "model-only" / "result.json")
    validate_document(document)
    resolved = TensorSpectraConfig.model_validate(document["run"]["config"])
    assert resolved.model.revision == pinned.revision
    assert document["run"]["model_metadata"]["revision"] == pinned.revision
    assert document["run"]["config_hash"] == config_hash(resolved)
    assert len(document["samples"]) == 1
    hub_info.assert_called_once_with(pinned.hf_id, revision="main")


def test_model_only_dry_run_reports_resolved_revision(monkeypatch, capsys) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    pinned = load_config(CONFIG_PATH).model
    monkeypatch.setattr(
        "tensor_spectra.config.io.HfApi.model_info",
        Mock(return_value=SimpleNamespace(sha=pinned.revision)),
    )

    assert runner.main(["run", "--model", pinned.hf_id, "--model.dtype=float32", "--dry-run"]) == 0

    plan = json.loads(capsys.readouterr().out)
    assert plan["model"]["revision"] == pinned.revision
    assert plan["all_targets_supported"] is True


def test_run_requires_model_or_config(capsys) -> None:
    with pytest.raises(SystemExit) as error:
        runner.main(["run"])

    assert error.value.code == 2
    assert "run requires --model HF_ID or --config PATH" in capsys.readouterr().err


def test_run_help_explains_model_revision_and_overrides(capsys) -> None:
    with pytest.raises(SystemExit) as error:
        runner.main(["run", "--help"])

    assert error.value.code == 0
    help_text = capsys.readouterr().out
    assert "--model HF_ID" in help_text
    assert "--revision REVISION" in help_text
    assert "latest main" in help_text
    assert "--dotted.path VALUE" in help_text
