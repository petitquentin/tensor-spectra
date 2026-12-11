"""Command-line interface: argument parsing and dispatch to the pipeline, figures, and explorer.

The run logic itself lives in :mod:`tensor_spectra.pipeline`.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tensor_spectra.config import load_config
from tensor_spectra.pipeline import (
    FULL_VARIANTS,
    RunOutcome,
    describe_plan,
    dry_run_plan,
    plan_full_analysis,
    run_full_analysis,
    run_pipeline,
)
from tensor_spectra.pipeline.full import DEFAULT_N_SAMPLES, DEFAULT_SEQUENCE_LENGTHS
from tensor_spectra.viz.names import FIGURE_NAMES

__all__ = ["RunOutcome", "dry_run_plan", "launch_explorer", "main", "run_pipeline"]


def launch_explorer(*args: Any, **kwargs: Any) -> None:
    """Start the Dash explorer, importing the web stack only when requested."""
    from tensor_spectra.web import run_server

    run_server(*args, **kwargs)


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
        "--resume",
        action="store_true",
        help="reuse per-sample checkpoints left by an interrupted run with the same config",
    )
    run_parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="return successfully when the canonical result already exists",
    )
    full_parser = subparsers.add_parser(
        "full",
        help="analyze one model with every analysis and render every figure into one folder",
        description="Full spectral analysis of a Hugging Face causal LM: complementary runs "
        f"({', '.join(FULL_VARIANTS)}) under OUT/runs, then every figure under OUT/figures, "
        "pgfplots tables under OUT/tables, and a gallery in OUT/index.html.",
        epilog="Other settings accept --dotted.path VALUE overrides applied to every run, e.g. "
        "--model.dtype float32 --model.device_map cuda --data.benchmark ruler.",
    )
    full_parser.add_argument(
        "--model", "--model.hf_id", dest="model_id", metavar="HF_ID", help="Hugging Face model ID"
    )
    full_parser.add_argument(
        "--revision",
        "--model.revision",
        metavar="REVISION",
        help="model commit SHA, branch, or tag (default: latest main)",
    )
    full_parser.add_argument("--out", required=True, help="output directory")
    full_parser.add_argument(
        "--sequence-lengths",
        nargs="+",
        type=int,
        default=list(DEFAULT_SEQUENCE_LENGTHS),
        help="prompt lengths in tokens (default: %(default)s)",
    )
    full_parser.add_argument(
        "--n-samples",
        type=int,
        default=DEFAULT_N_SAMPLES,
        help="prompts per length (default: %(default)s)",
    )
    full_parser.add_argument(
        "--runs",
        nargs="+",
        help=f"runs to perform (space/comma separated, default all): {', '.join(FULL_VARIANTS)}",
    )
    full_parser.add_argument(
        "--targets", nargs="+", help="restrict every run to these targets (default: all supported)"
    )
    full_parser.add_argument(
        "--pgf", action="store_true", help="also write every figure as PGF next to its PNG"
    )
    full_parser.add_argument("--dpi", type=int, default=150)
    full_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the planned runs and targets (fetches only the model configuration)",
    )
    full_parser.add_argument(
        "--resume", action="store_true", help="reuse per-sample checkpoints of interrupted runs"
    )
    full_parser.add_argument(
        "--skip-existing", action="store_true", help="keep runs whose result already exists"
    )
    full_parser.add_argument(
        "--figures-only",
        action="store_true",
        help="only re-render figures and index from the results already under OUT/runs",
    )
    figures_parser = subparsers.add_parser(
        "figures", help="render static figures from result JSON files"
    )
    figures_parser.add_argument(
        "--input", nargs="+", required=True, help="result JSON file(s) or directories"
    )
    figures_parser.add_argument(
        "--format",
        choices=("png", "pgf", "dat"),
        default="png",
        help="dat writes pgfplots data tables of metric_depth, layer_spectra, occupied_levels "
        "and rope_comparison",
    )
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
    figures_parser.add_argument(
        "--metrics",
        nargs="+",
        help="metric_depth paths (space/comma separated), e.g. singular_values.1 "
        "sigma_ratios.10 offset.cos_u1_ones centered.energy_rank.0.95",
    )
    figures_parser.add_argument(
        "--depth",
        choices=("layer", "relative"),
        default="layer",
        help="metric_depth x axis: layer index, or relative depth to overlay models",
    )
    figures_parser.add_argument(
        "--band",
        choices=("minmax", "quantile"),
        default="minmax",
        help="metric_depth band over units and samples: min-max or 10-90%%",
    )
    explore_parser = subparsers.add_parser("explore", help="launch the interactive web explorer")
    explore_parser.add_argument(
        "--input",
        nargs="+",
        help="optional initial result JSON files or directories (several are overlaid)",
    )
    explore_parser.add_argument("--host", default="127.0.0.1")
    explore_parser.add_argument("--port", type=int, default=8050)
    explore_parser.add_argument("--debug", action="store_true")
    return parser


def _split_values(values: Sequence[str] | None) -> list[str] | None:
    if values is None:
        return None
    return [part for value in values for part in value.split(",") if part]


def _full(parser: argparse.ArgumentParser, args: argparse.Namespace, overrides: list[str]) -> int:
    if args.model_id is None and not args.figures_only:
        parser.error("full requires --model HF_ID (or --figures-only)")
    if args.n_samples < 1 or any(length < 1 for length in args.sequence_lengths):
        parser.error("--n-samples and --sequence-lengths must be positive")
    options: dict[str, Any] = {
        "revision": args.revision,
        "overrides": overrides,
        "sequence_lengths": args.sequence_lengths,
        "n_samples": args.n_samples,
        "variants": _split_values(args.runs),
        "targets": _split_values(args.targets),
    }
    if args.dry_run:
        if args.model_id is None:
            parser.error("--dry-run requires --model HF_ID")
        plan = plan_full_analysis(args.model_id, args.out, **options)
        print(json.dumps(describe_plan(plan), indent=2))
        return 0 if any(variant.config is not None for variant in plan) else 2
    outcome = run_full_analysis(
        args.model_id,
        args.out,
        **options,
        formats=("png", "pgf") if args.pgf else ("png",),
        dpi=args.dpi,
        resume=args.resume,
        skip_existing=args.skip_existing,
        figures_only=args.figures_only,
    )
    return 2 if outcome.errors or not outcome.results else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and return a process exit code."""
    # Progress lines must reach a redirected log (nohup, cluster jobs) as they are printed,
    # not when a block buffer fills: a long run would otherwise look stalled.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(line_buffering=True)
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
                metrics=_split_values(args.metrics),
                depth=args.depth,
                band=args.band,
            )
            kind = "table" if args.format == "dat" else "figure"
            print(f"Wrote {len(paths)} {kind}(s) to {Path(args.out)}")
            return 0
        if args.command == "full":
            return _full(parser, args, overrides)
        if args.command != "run":
            parser.error(f"unsupported command: {args.command}")
        if args.config is None and args.model_id is None:
            parser.error("run requires --model HF_ID or --config PATH")
        config = load_config(args.config, overrides, model_id=args.model_id, revision=args.revision)
        if args.dry_run:
            plan = dry_run_plan(config)
            print(json.dumps(plan, indent=2, sort_keys=True))
            return 0 if plan["all_targets_supported"] else 2
        run_pipeline(config, skip_existing=args.skip_existing, resume=args.resume)
        return 0
    except SystemExit:
        raise
    except Exception as exc:
        print(f"TensorSpectra error: {exc}", file=sys.stderr)
        return 2
