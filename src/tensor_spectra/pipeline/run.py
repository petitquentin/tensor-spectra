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
                "task": config.data.task,
                "sequence_length": length,
                "sample": sample_index,
                "static": False,
                "architecture_support": support[target],
            }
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


def _failure(sample_id: int | None, target: str, stage: str, error: str) -> dict[str, Any]:
    return {"sample_id": sample_id, "target": target, "stage": stage, "error": error}


def _analyze_bundles(
    bundles: dict[str, TargetBundle],
    config: TensorSpectraConfig,
    failures: list[dict[str, Any]],
    *,
    sample_id: int | None,
) -> tuple[dict[str, Any], int]:
    """Analyze each target in isolation (a failing target does not sink the sample)."""
    analyzed_targets: dict[str, Any] = {}
    matrix_count = 0
    calibration = calibration_for(bundles, config)
    for target, bundle in bundles.items():
        try:
            analyzed_targets[target] = analyze_target(bundle, config, calibration)
            matrix_count += len(bundle.records)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            failures.append(_failure(sample_id, target, "analysis", error))
            print(f"Sample {sample_id}, target {target} failed: {error}", file=sys.stderr)
    attach_attention_aware(analyzed_targets, bundles, config)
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


def _analyze_and_checkpoint(
    bundles: dict[str, TargetBundle],
    config: TensorSpectraConfig,
    failures: list[dict[str, Any]],
    store: CheckpointStore,
    *,
    sample_id: int | None,
) -> SampleCheckpoint:
    first_failure = len(failures)
    analyzed_targets, matrix_count = _analyze_bundles(
        bundles, config, failures, sample_id=sample_id
    )
    checkpoint = SampleCheckpoint(
        sample_id=sample_id,
        analysis=analyzed_targets,
        matrix_count=matrix_count,
        failures=failures[first_failure:],
        captured_targets=list(bundles),
    )
    store.save(checkpoint)
    return checkpoint


def _calibration_input_ids(
    config: TensorSpectraConfig, tokenizer: Any, device: torch.device
) -> torch.Tensor | None:
    """Token IDs whose forward pass records projection inputs for whitened weights.

    Only model-only runs need this: activation runs capture weights, and their calibration
    inputs, with their first sample. The first sample of the first sequence length is used.
    """
    if not config.whitened_targets():
        return None
    adapter = build_benchmark_adapter(config, tokenizer)
    if adapter is None:
        return None
    return adapter.samples(config.data.sequence_lengths[0])[0].input_ids.to(device)


def run_pipeline(
    config: TensorSpectraConfig,
    *,
    skip_existing: bool = False,
    resume: bool = False,
) -> RunOutcome:
    """Execute a complete TensorSpectra run and persist its result.

    Every analyzed sample is checkpointed under ``<run dir>/.checkpoints``. With
    ``resume=True``, samples whose checkpoint matches the current configuration hash are
    restored instead of recomputed; samples whose extraction failed are retried. Checkpoints
    are deleted once the final result is written.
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
            try:
                calibration_ids = _calibration_input_ids(config, tokenizer, device)
                bundles = capture_targets(
                    model,
                    calibration_ids,
                    config,
                    attention_mask=None
                    if calibration_ids is None
                    else torch.ones_like(calibration_ids, device=device),
                )
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                failures.extend(
                    _failure(None, target, "extraction", error)
                    for target in config.targets.selected
                )
                bundles = {}
            record(_analyze_and_checkpoint(bundles, config, failures, store, sample_id=None), None)

    static_captured = False
    for sample_id, sample in enumerate(samples):
        restored = store.load(sample_id) if resume else None
        if restored is not None:
            print(f"Restored sample {sample_id + 1}/{total} from checkpoint")
            failures.extend(restored.failures)
            static_captured = static_captured or any(
                _is_static(target) for target in restored.captured_targets
            )
            record(restored, sample)
            continue
        print(f"Analyzing sample {sample_id + 1}/{total}")
        # Static targets do not depend on the input: capture them with the first sample only.
        include_static = not static_captured
        attempted_targets = [
            target for target in config.targets.selected if include_static or not _is_static(target)
        ]
        try:
            sample_input_ids = sample.input_ids.to(device)
            attention_mask = torch.ones_like(sample_input_ids, device=device)
            bundles = capture_targets(
                model,
                sample_input_ids,
                config,
                attention_mask=attention_mask,
                include_static=include_static,
            )
        except Exception as exc:  # Per-sample isolation is an explicit CLI contract.
            error = f"{type(exc).__name__}: {exc}"
            failures.extend(
                _failure(sample_id, target, "extraction", error) for target in attempted_targets
            )
            print(f"Sample {sample_id} failed: {error}", file=sys.stderr)
            continue
        static_captured = static_captured or any(_is_static(target) for target in bundles)
        record(
            _analyze_and_checkpoint(bundles, config, failures, store, sample_id=sample_id),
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
