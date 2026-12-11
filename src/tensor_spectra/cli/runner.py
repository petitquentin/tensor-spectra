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
from tensor_spectra.pipeline import RunOutcome, dry_run_plan, run_pipeline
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
        help="dat writes pgfplots data tables of metric_depth, layer_spectra and occupied_levels",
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
