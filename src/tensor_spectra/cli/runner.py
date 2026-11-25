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

from tensor_spectra.analysis import cross_target_agreement
from tensor_spectra.analysis import run as analyze_targets
from tensor_spectra.approx import analyze_attention_aware
from tensor_spectra.config import TensorSpectraConfig, load_config
from tensor_spectra.data import load_benchmark_samples
from tensor_spectra.extraction import capture_targets, default_registry
from tensor_spectra.logging import LoggedSample, result_path, write_many
from tensor_spectra.models import describe, input_device, load_model_and_tokenizer
from tensor_spectra.viz.names import FIGURE_NAMES


def launch_explorer(*args: Any, **kwargs: Any) -> None:
    """Start the Dash explorer, importing the web stack only when requested."""
    from tensor_spectra.web import run_server

    run_server(*args, **kwargs)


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
        if default_registry.resolve(target).static:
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
    static_only = all(default_registry.resolve(target).static for target in config.targets.selected)
    samples = [] if static_only else load_benchmark_samples(config, tokenizer)
    device = input_device(model)

    successes: list[LoggedSample] = []
    successful_sample_count = 0
    failures: list[dict[str, Any]] = []
    total = len(samples)
    if not samples:
        try:
            bundles = capture_targets(model, None, config)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            failures.extend(
                {
                    "sample_id": None,
                    "target": target,
                    "stage": "extraction",
                    "error": error,
                }
                for target in config.targets.selected
            )
            bundles = {}
        analyzed_targets, matrix_count = _analyze_bundles(bundles, config, failures, sample_id=None)
        if analyzed_targets:
            if any(not default_registry.resolve(target).static for target in analyzed_targets):
                successful_sample_count += 1
            successes.append(
                LoggedSample(
                    0,
                    {
                        "targets": analyzed_targets,
                        "summary": {
                            "target_count": len(analyzed_targets),
                            "matrix_count": matrix_count,
                            "cross_target": cross_target_agreement(analyzed_targets),
                        },
                    },
                    None,
                )
            )

    static_captured = False
    for sample_id, sample in enumerate(samples):
        print(f"Analyzing sample {sample_id + 1}/{total}")
        include_static = not static_captured
        attempted_targets = [
            target
            for target in config.targets.selected
            if include_static or not default_registry.resolve(target).static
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
            for target in attempted_targets:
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
        static_captured = static_captured or any(
            default_registry.resolve(target).static for target in bundles
        )
        analyzed_targets, matrix_count = _analyze_bundles(
            bundles, config, failures, sample_id=sample_id
        )
        if analyzed_targets:
            if any(not default_registry.resolve(target).static for target in analyzed_targets):
                successful_sample_count += 1
            successes.append(
                LoggedSample(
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
    print(
        f"Wrote {written_path} ({successful_sample_count} successful samples, "
        f"{len(failures)} target failures)"
    )
    return RunOutcome(written_path, successful_sample_count, len(failures))


def _analyze_bundles(
    bundles: dict[str, Any],
    config: TensorSpectraConfig,
    failures: list[dict[str, Any]],
    *,
    sample_id: int | None,
) -> tuple[dict[str, Any], int]:
    analyzed_targets: dict[str, Any] = {}
    matrix_count = 0
    for target, bundle in bundles.items():
        try:
            target_result = analyze_targets({target: bundle}, config)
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
    functional = analyze_attention_aware(bundles, config)
    for target in ("kv_cache.K", "kv_cache.V"):
        approximation = analyzed_targets.get(target, {}).get("approximation")
        if isinstance(approximation, dict) and approximation.get("enabled"):
            approximation["attention_aware"] = functional
    return analyzed_targets, matrix_count


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m tensor_spectra",
        epilog="Start with: python -m tensor_spectra run --model ORG/MODEL. "
        "Use run --help for model and analysis options.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser(
        "run",
        help="run an end-to-end spectral analysis",
        description="Analyze a Hugging Face causal LM selected with --model or a YAML config.",
        epilog="Other settings accept --dotted.path VALUE overrides, e.g. "
        "--model.dtype float32 --data.sequence_lengths '[128]'. "
        "Without --config, schema defaults are used for all other settings.",
    )
    run_parser.add_argument("--config", help="optional path to a YAML configuration")
    run_parser.add_argument(
        "--model",
        "--model.hf_id",
        dest="model_id",
        metavar="HF_ID",
        help="Hugging Face model ID (overrides the YAML model; defaults to latest main)",
    )
    run_parser.add_argument(
        "--revision",
        "--model.revision",
        metavar="REVISION",
        help="model commit SHA, branch, or tag; with --model, omission uses latest main",
    )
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
    figures_parser = subparsers.add_parser(
        "figures", help="render static figures from result JSON files"
    )
    figures_parser.add_argument(
        "--input", nargs="+", required=True, help="result JSON file(s) or directories"
    )
    figures_parser.add_argument("--format", choices=("png", "pgf"), default="png")
    figures_parser.add_argument("--out", required=True, help="output directory")
    figures_parser.add_argument(
        "--only",
        nargs="+",
        help=f"figure names (space/comma separated): {', '.join(FIGURE_NAMES)}",
    )
    figures_parser.add_argument("--targets", nargs="+", help="target names")
    figures_parser.add_argument("--models", nargs="+", help="model IDs")
    figures_parser.add_argument("--sequence-lengths", nargs="+", type=int)
    figures_parser.add_argument("--layers", nargs="+", type=int)
    figures_parser.add_argument("--units", nargs="+", type=int)
    figures_parser.add_argument("--dpi", type=int, default=200)
    explore_parser = subparsers.add_parser("explore", help="launch the interactive web explorer")
    explore_parser.add_argument("--input", help="optional initial result JSON or directory")
    explore_parser.add_argument("--host", default="127.0.0.1")
    explore_parser.add_argument("--port", type=int, default=8050)
    explore_parser.add_argument("--debug", action="store_true")
    return parser


def _split_values(values: Sequence[str] | None) -> list[str] | None:
    if values is None:
        return None
    return [part for value in values for part in value.split(",") if part]


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and return a process exit code."""
    parser = _parser()
    try:
        args, overrides = parser.parse_known_args(argv)
        if args.command == "explore":
            if overrides:
                parser.error(f"unrecognized explorer arguments: {' '.join(overrides)}")
            launch_explorer(args.input, host=args.host, port=args.port, debug=args.debug)
            return 0
        if args.command == "figures":
            if overrides:
                parser.error(f"unrecognized figure arguments: {' '.join(overrides)}")
            from tensor_spectra.viz import ViewFilters, load_results, render_figures

            only = _split_values(args.only)
            targets = _split_values(args.targets)
            models = _split_values(args.models)
            filters = ViewFilters(
                targets=frozenset(targets) if targets else None,
                models=frozenset(models) if models else None,
                sequence_lengths=frozenset(args.sequence_lengths)
                if args.sequence_lengths
                else None,
                layers=frozenset(args.layers) if args.layers else None,
                units=frozenset(args.units) if args.units else None,
            )
            paths = render_figures(
                load_results(args.input),
                args.out,
                format=args.format,
                only=only,
                filters=filters,
                dpi=args.dpi,
            )
            print(f"Wrote {len(paths)} figure(s) to {Path(args.out)}")
            return 0
        if args.command != "run":
            parser.error(f"unsupported command: {args.command}")
        if args.config is None and args.model_id is None:
            parser.error("run requires --model HF_ID or --config PATH")
        config = load_config(args.config, overrides, model_id=args.model_id, revision=args.revision)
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
