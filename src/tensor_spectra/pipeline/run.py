"""End-to-end run: model loading, benchmark data, extraction, analysis, and logging.

This module holds the programmatic pipeline; ``tensor_spectra.cli`` only parses
arguments and dispatches here.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from tensor_spectra.analysis import (
    analyze_target,
    attach_attention_aware,
    calibration_for,
    cross_target_agreement,
)
from tensor_spectra.config import TensorSpectraConfig
from tensor_spectra.data import BenchmarkSample, build_benchmark_adapter, load_benchmark_samples
from tensor_spectra.extraction import TargetBundle, capture_targets, default_registry
from tensor_spectra.logging import LoggedSample, result_path, write_many
from tensor_spectra.models import describe, input_device, load_model_and_tokenizer
from tensor_spectra.pipeline.checkpoint import CheckpointStore, SampleCheckpoint
from tensor_spectra.results import CalibrationSample


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """Concise result returned by the programmatic runner."""

    output_path: Path
    successful_sample_count: int
    failure_count: int
    skipped: bool = False


def _model_metadata(config: TensorSpectraConfig, architecture: dict[str, Any]) -> dict[str, Any]:
    metadata = {
        "hf_id": config.model.hf_id,
        "revision": config.model.revision,
        "dtype": config.model.dtype,
        "attn_implementation": config.model.attn_implementation,
        "architecture": architecture,
    }
    if "attention_probs" in config.targets.selected:
        metadata["effective_attn_implementation"] = "eager"
    return metadata


def _is_static(target: str) -> bool:
    return default_registry.resolve(target).static


def dry_run_plan(config: TensorSpectraConfig) -> dict[str, Any]:
    """Load and inspect the model, then report the full planned grid."""
    model, _ = load_model_and_tokenizer(config)
    architecture = describe(model)
    support: dict[str, dict[str, Any]] = {}
    all_supported = True
    for target in config.targets.selected:
        status = default_registry.support(target, model, config)
        support[target] = {
            "supported": status.supported,
            "level": status.level.value,
            "reason": status.reason,
        }
        all_supported = all_supported and status.supported

    grid: list[dict[str, Any]] = []
    for target in config.targets.selected:
        if _is_static(target):
            grid.append(
                {
                    "target": target,
                    "task": None,
                    "sequence_length": None,
                    "sample": None,
                    "static": True,
                    "architecture_support": support[target],
                }
            )
            continue
        grid.extend(
            {
                "target": target,
                "task": task,
                "sequence_length": length,
                "sample": sample_index,
                "static": False,
                "architecture_support": support[target],
            }
            for task in config.data.tasks
            for length in config.data.sequence_lengths
            for sample_index in range(config.data.n_samples)
        )
    return {
        "dry_run": True,
        "model": _model_metadata(config, architecture),
        "all_targets_supported": all_supported,
        "target_support": support,
        "grid_count": len(grid),
        "grid": grid,
    }


def _failure(sample_id: int | None, target: str | None, stage: str, error: str) -> dict[str, Any]:
    return {"sample_id": sample_id, "target": target, "stage": stage, "error": error}


def _calibration_sample(sample: BenchmarkSample, sample_id: int | None) -> CalibrationSample:
    """Describe the sample whose forward pass captured a set of bundles."""
    return {
        "sample_id": sample_id,
        "task": sample.task,
        "source_index": sample.source_index,
        "sequence_length": sample.target_length,
        "token_length_actual": sample.actual_length,
    }


def _analyze_bundles(
    bundles: dict[str, TargetBundle],
    config: TensorSpectraConfig,
    failures: list[dict[str, Any]],
    *,
    sample_id: int | None,
    calibration_sample: CalibrationSample | None,
) -> tuple[dict[str, Any], int]:
    """Analyze each target in isolation (a failing target does not sink the sample)."""
    analyzed_targets: dict[str, Any] = {}
    matrix_count = 0
    calibration = calibration_for(bundles, config, calibration_sample)
    for target, bundle in bundles.items():
        try:
            analyzed_targets[target] = analyze_target(bundle, config, calibration)
            matrix_count += len(bundle.records)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            failures.append(_failure(sample_id, target, "analysis", error))
            print(f"Sample {sample_id}, target {target} failed: {error}", file=sys.stderr)
    try:
        attach_attention_aware(analyzed_targets, bundles, config)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        failures.append(_failure(sample_id, None, "attention_aware", error))
        print(f"Sample {sample_id}, attention-aware analysis failed: {error}", file=sys.stderr)
    return analyzed_targets, matrix_count


def _logged_sample(
    sample_id: int,
    analyzed_targets: dict[str, Any],
    matrix_count: int,
    sample: BenchmarkSample | None,
) -> LoggedSample:
    return LoggedSample(
        sample_id,
        {
            "targets": analyzed_targets,
            "summary": {
                "target_count": len(analyzed_targets),
                "matrix_count": matrix_count,
                "cross_target": cross_target_agreement(analyzed_targets),
            },
        },
        sample,
    )


def _extraction_failures(
    sample_id: int | None, errors: dict[str, str], failures: list[dict[str, Any]]
) -> None:
    for target, error in errors.items():
        failures.append(_failure(sample_id, target, "extraction", error))
        label = "Model-level" if sample_id is None else f"Sample {sample_id}"
        print(f"{label} extraction of {target} failed: {error}", file=sys.stderr)


def _analyze_and_checkpoint(
    bundles: dict[str, TargetBundle],
    config: TensorSpectraConfig,
    failures: list[dict[str, Any]],
    store: CheckpointStore,
    *,
    sample_id: int | None,
    extraction_errors: dict[str, str],
    calibration_sample: CalibrationSample | None,
) -> SampleCheckpoint:
    """Analyze one sample's bundles and checkpoint it unless some extraction failed.

    A sample with failed extractions is not checkpointed, so ``--resume`` captures it again.
    ``calibration_sample`` describes the sample the bundles were captured from.
    """
    first_failure = len(failures)
    _extraction_failures(sample_id, extraction_errors, failures)
    analyzed_targets, matrix_count = _analyze_bundles(
        bundles,
        config,
        failures,
        sample_id=sample_id,
        calibration_sample=calibration_sample,
    )
    checkpoint = SampleCheckpoint(
        sample_id=sample_id,
        analysis=analyzed_targets,
        matrix_count=matrix_count,
        failures=failures[first_failure:],
        captured_targets=list(bundles),
    )
    if not extraction_errors:
        store.save(checkpoint)
    return checkpoint


def _calibration_input_sample(
    config: TensorSpectraConfig, tokenizer: Any
) -> BenchmarkSample | None:
    """Sample whose forward pass records projection inputs for whitened weights.

    Only model-only runs need this: activation runs capture weights, and their calibration
    inputs, with their first sample. The first sample of the first sequence length is used.
    """
    if not config.whitened_targets():
        return None
    adapter = build_benchmark_adapter(config, tokenizer)
    if adapter is None:
        return None
    return adapter.samples(config.data.sequence_lengths[0])[0]


def run_pipeline(
    config: TensorSpectraConfig,
    *,
    skip_existing: bool = False,
    resume: bool = False,
) -> RunOutcome:
    """Execute a complete TensorSpectra run and persist its result.

    A failing target only fails itself: the other targets of its sample are still captured
    and analyzed. Static targets are captured with the first sample, and those whose
    capture failed are retried with the next one.

    Every analyzed sample is checkpointed under ``<run dir>/.checkpoints``. With
    ``resume=True``, samples whose checkpoint matches the current configuration hash are
    restored instead of recomputed; samples with any failed extraction are captured again.
    Checkpoints are deleted once the final result is written.
    """
    output_path = result_path(config)
    if skip_existing and output_path.is_file():
        print(f"Skipping existing result: {output_path}")
        return RunOutcome(output_path, 0, 0, skipped=True)

    store = CheckpointStore(config)
    if not resume:
        store.clear()

    print(f"Loading model: {config.model.hf_id}@{config.model.revision}")
    model, tokenizer = load_model_and_tokenizer(config)
    architecture = describe(model)
    default_registry.validate(config.targets.selected, model, config)
    static_only = all(_is_static(target) for target in config.targets.selected)
    samples = [] if static_only else load_benchmark_samples(config, tokenizer)
    device = input_device(model)

    successes: list[LoggedSample] = []
    successful_sample_count = 0
    failures: list[dict[str, Any]] = []
    total = len(samples)

    def record(checkpoint: SampleCheckpoint, sample: BenchmarkSample | None) -> None:
        nonlocal successful_sample_count
        if not checkpoint.analysis:
            return
        if any(not _is_static(target) for target in checkpoint.analysis):
            successful_sample_count += 1
        successes.append(
            _logged_sample(
                0 if checkpoint.sample_id is None else checkpoint.sample_id,
                checkpoint.analysis,
                checkpoint.matrix_count,
                sample,
            )
        )

    if not samples:
        # Model-only run: static targets are extracted once, without a forward pass unless
        # whitening needs calibration inputs.
        restored = store.load(None) if resume else None
        if restored is not None:
            print("Restored model-level analysis from checkpoint")
            failures.extend(restored.failures)
            record(restored, None)
        else:
            errors: dict[str, str] = {}
            calibration_input: BenchmarkSample | None = None
            try:
                calibration_input = _calibration_input_sample(config, tokenizer)
                calibration_ids = (
                    None if calibration_input is None else calibration_input.input_ids.to(device)
                )
                bundles = capture_targets(
                    model,
                    calibration_ids,
                    config,
                    attention_mask=None
                    if calibration_ids is None
                    else torch.ones_like(calibration_ids, device=device),
                    failures=errors,
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                errors = dict.fromkeys(config.targets.selected, error)
                bundles = {}
            record(
                _analyze_and_checkpoint(
                    bundles,
                    config,
                    failures,
                    store,
                    sample_id=None,
                    extraction_errors=errors,
                    calibration_sample=None
                    if calibration_input is None
                    else _calibration_sample(calibration_input, None),
                ),
                None,
            )

    # Restore every checkpoint first: static targets they hold must not be captured again.
    restored_samples = (
        {sample_id: store.load(sample_id) for sample_id in range(len(samples))} if resume else {}
    )
    static_targets = [target for target in config.targets.selected if _is_static(target)]
    captured_static = {
        target
        for checkpoint in restored_samples.values()
        if checkpoint is not None
        for target in checkpoint.captured_targets
        if _is_static(target)
    }
    for sample_id, sample in enumerate(samples):
        restored = restored_samples.get(sample_id)
        if restored is not None:
            print(f"Restored sample {sample_id + 1}/{total} from checkpoint")
            failures.extend(restored.failures)
            record(restored, sample)
            continue
        print(f"Analyzing sample {sample_id + 1}/{total}")
        # Static targets do not depend on the input: capture each one with a single sample.
        attempted_targets = [
            target
            for target in config.targets.selected
            if not _is_static(target) or target not in captured_static
        ]
        errors = {}
        calibration_sample: CalibrationSample | None = None
        try:
            sample_input_ids = sample.input_ids.to(device)
            attention_mask = torch.ones_like(sample_input_ids, device=device)
            bundles = capture_targets(
                model,
                sample_input_ids,
                config,
                attention_mask=attention_mask,
                targets=attempted_targets,
                failures=errors,
            )
            calibration_sample = _calibration_sample(sample, sample_id)
        except Exception as exc:  # Errors common to every target (e.g. a malformed sample).
            error = f"{type(exc).__name__}: {exc}"
            errors = dict.fromkeys(attempted_targets, error)
            bundles = {}
        captured_static.update(target for target in bundles if target in static_targets)
        record(
            _analyze_and_checkpoint(
                bundles,
                config,
                failures,
                store,
                sample_id=sample_id,
                extraction_errors=errors,
                calibration_sample=calibration_sample,
            ),
            sample,
        )
    print(
        f"Completed {successful_sample_count}/{total} successful samples, "
        f"{len(failures)} target failures"
    )

    written_path = write_many(
        successes,
        config,
        failures=failures,
        model_metadata=_model_metadata(config, architecture),
    )
    store.clear()
    print(
        f"Wrote {written_path} ({successful_sample_count} successful samples, "
        f"{len(failures)} target failures)"
    )
    return RunOutcome(written_path, successful_sample_count, len(failures))
