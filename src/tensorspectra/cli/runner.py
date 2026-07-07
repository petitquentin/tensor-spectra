"""End-to-end model, data, extraction, analysis, and logging runner."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from tensorspectra.analysis import run as analyze_targets
from tensorspectra.config import TensorSpectraConfig, load_config
from tensorspectra.data import load_benchmark_samples
from tensorspectra.extraction import capture_targets, default_registry
from tensorspectra.logging import LoggedSample, result_path, write_many
from tensorspectra.models import describe, input_device, load_model_and_tokenizer


@dataclass(frozen=True, slots=True)
class RunOutcome:
    """Concise result returned by the programmatic runner."""

    output_path: Path
    successful_sample_count: int
    failure_count: int
    skipped: bool = False


def _model_metadata(config: TensorSpectraConfig, architecture: dict[str, Any]) -> dict[str, Any]:
    return {
        "hf_id": config.model.hf_id,
        "revision": config.model.revision,
        "dtype": config.model.dtype,
        "attn_implementation": config.model.attn_implementation,
        "architecture": architecture,
    }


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

    grid = [
        {
            "target": target,
            "task": config.data.task,
            "sequence_length": length,
            "sample": sample_index,
            "architecture_support": support[target],
        }
        for target in config.targets.selected
        for length in config.data.sequence_lengths
        for sample_index in range(config.data.n_samples)
    ]
    return {
        "dry_run": True,
        "model": _model_metadata(config, architecture),
        "all_targets_supported": all_supported,
        "target_support": support,
        "grid_count": len(grid),
        "grid": grid,
    }


def run_pipeline(config: TensorSpectraConfig, *, skip_existing: bool = False) -> RunOutcome:
    """Execute a complete TensorSpectra run and persist its result."""
    output_path = result_path(config)
    if skip_existing and output_path.is_file():
        print(f"Skipping existing result: {output_path}")
        return RunOutcome(output_path, 0, 0, skipped=True)

    print(f"Loading model: {config.model.hf_id}@{config.model.revision}")
    model, tokenizer = load_model_and_tokenizer(config)
    architecture = describe(model)
    default_registry.validate(config.targets.selected, model, config)
    samples = load_benchmark_samples(config, tokenizer)
    device = input_device(model)

    successes: list[LoggedSample] = []
    failures: list[dict[str, Any]] = []
    total = len(samples)
    for sample_id, sample in enumerate(samples):
        print(f"Analyzing sample {sample_id + 1}/{total}")
        try:
            sample_input_ids = sample.input_ids.to(device)
            attention_mask = torch.ones_like(sample_input_ids, device=device)
            bundles = capture_targets(
                model,
                sample_input_ids,
                config,
                attention_mask=attention_mask,
            )
        except Exception as exc:  # Per-sample isolation is an explicit CLI contract.
            error = f"{type(exc).__name__}: {exc}"
            for target in config.targets.selected:
                failures.append(
                    {
                        "sample_id": sample_id,
                        "target": target,
                        "stage": "extraction",
                        "error": error,
                    }
                )
            print(f"Sample {sample_id} failed: {error}", file=sys.stderr)
            continue

        analyzed_targets: dict[str, Any] = {}
        matrix_count = 0
        for target in config.targets.selected:
            try:
                target_result = analyze_targets({target: bundles[target]}, config)
                analyzed_targets.update(target_result["targets"])
                matrix_count += int(target_result["summary"]["matrix_count"])
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                failures.append(
                    {
                        "sample_id": sample_id,
                        "target": target,
                        "stage": "analysis",
                        "error": error,
                    }
                )
                print(f"Sample {sample_id}, target {target} failed: {error}", file=sys.stderr)
        if analyzed_targets:
            successes.append(
                LoggedSample(
                    sample_id,
                    {
                        "targets": analyzed_targets,
                        "summary": {
                            "target_count": len(analyzed_targets),
                            "matrix_count": matrix_count,
                        },
                    },
                    sample,
                )
            )

    written_path = write_many(
        successes,
        config,
        failures=failures,
        model_metadata=_model_metadata(config, architecture),
    )
    print(
        f"Wrote {written_path} ({len(successes)} successful samples, "
        f"{len(failures)} target failures)"
    )
    return RunOutcome(written_path, len(successes), len(failures))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m tensorspectra")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="run an end-to-end spectral analysis")
    run_parser.add_argument("--config", required=True, help="path to a YAML configuration")
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="load the model and report the grid without analysis",
    )
    run_parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="return successfully when the canonical result already exists",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and return a process exit code."""
    parser = _parser()
    try:
        args, overrides = parser.parse_known_args(argv)
        if args.command != "run":
            parser.error(f"unsupported command: {args.command}")
        config = load_config(args.config, overrides)
        if args.dry_run:
            plan = dry_run_plan(config)
            print(json.dumps(plan, indent=2, sort_keys=True))
            return 0 if plan["all_targets_supported"] else 2
        run_pipeline(config, skip_existing=args.skip_existing)
        return 0
    except SystemExit:
        raise
    except Exception as exc:
        print(f"TensorSpectra error: {exc}", file=sys.stderr)
        return 2
