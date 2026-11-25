"""Reproducible performance benchmark for the TensorSpectra analysis stages.

Runs each analysis stage on deterministic synthetic bundles shaped like a real model
(see ``tensor_spectra.testing.PRESETS``), without loading a model or touching the
network, and reports the median wall time per stage.

Examples::

    uv run python benchmarks/bench_analysis.py --preset tinyllama --seq-len 512
    uv run python benchmarks/bench_analysis.py --preset golden --save baseline.json
    uv run python benchmarks/bench_analysis.py --preset tinyllama --compare baseline.json
    uv run python benchmarks/bench_analysis.py --stages crosslayer --profile

Stages:
  spectral      analyze_matrix on every record (the per-matrix spectral engine)
  crosslayer    inter-layer similarity measures and clustering per target
  approximation low-rank, quantization, and combined curves per target
  functional    attention-aware Q/K/V approximation error
  run           the complete ``tensor_spectra.analysis.run`` on all bundles at once
"""

from __future__ import annotations

import argparse
import cProfile
import json
import os
import platform
import pstats
import statistics
import sys
import time
from collections.abc import Callable
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import torch

from tensor_spectra.analysis import run as analyze
from tensor_spectra.analysis.crosslayer import analyze_cross_layer
from tensor_spectra.approx import analyze_attention_aware, analyze_bundle_approximation
from tensor_spectra.config import TensorSpectraConfig, load_config
from tensor_spectra.extraction import TargetBundle
from tensor_spectra.spectral import SpectralOptions, analyze_matrix
from tensor_spectra.testing import PRESETS, synthetic_bundles

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "tests" / "configs" / "tiny.yaml"
STAGES = ("spectral", "crosslayer", "approximation", "functional", "run")
DEFAULT_TARGETS = ("kv_cache.K", "kv_cache.V", "queries.Q")


def _config(path: Path, overrides: list[str], targets: tuple[str, ...]) -> TensorSpectraConfig:
    return load_config(
        path,
        [
            "--targets.selected",
            "[" + ", ".join(targets) + "]",
            "--approximation.attention_aware.enabled",
            "true",
            *overrides,
        ],
    )


def _stage_functions(
    bundles: dict[str, TargetBundle], config: TensorSpectraConfig
) -> dict[str, Callable[[], Any]]:
    options = SpectralOptions.from_analysis_config(config.analysis)
    return {
        "spectral": lambda: [
            analyze_matrix(record.matrix, options)
            for bundle in bundles.values()
            for record in bundle.records
        ],
        "crosslayer": lambda: [analyze_cross_layer(bundle, config) for bundle in bundles.values()],
        "approximation": lambda: [
            analyze_bundle_approximation(bundle, config) for bundle in bundles.values()
        ],
        "functional": lambda: analyze_attention_aware(bundles, config),
        "run": lambda: analyze(bundles, config),
    }


def _time(function: Callable[[], Any], repeat: int, warmup: int) -> list[float]:
    for _ in range(warmup):
        function()
    durations = []
    for _ in range(repeat):
        start = time.perf_counter()
        function()
        durations.append(time.perf_counter() - start)
    return durations


def _environment() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
        "cuda_available": torch.cuda.is_available(),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--preset", choices=sorted(PRESETS), default="tinyllama")
    parser.add_argument("--seq-len", type=int, help="override the preset token count")
    parser.add_argument("--layers", type=int, help="override the preset layer count")
    parser.add_argument("--targets", nargs="+", default=list(DEFAULT_TARGETS))
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="ARG",
        help="extra config override token, repeatable (e.g. --override=--cross_layer.enabled "
        "--override=false)",
    )
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--threads", type=int, help="torch.set_num_threads value")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--device", default="cpu", help="device holding the bundles, like a real capture (cpu/cuda)"
    )
    parser.add_argument("--profile", action="store_true", help="print a cProfile per stage")
    parser.add_argument("--save", type=Path, help="write the timing report as JSON")
    parser.add_argument("--compare", type=Path, help="baseline JSON report to compare with")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.threads:
        torch.set_num_threads(args.threads)
    shape = PRESETS[args.preset]
    if args.seq_len:
        shape = replace(shape, seq_len=args.seq_len)
    if args.layers:
        shape = replace(shape, n_layers=args.layers)
    targets = tuple(args.targets)
    config = _config(args.config, args.override, targets)

    build_start = time.perf_counter()
    bundles = synthetic_bundles(shape, targets=targets, seed=args.seed)
    if args.device != "cpu":
        bundles = {
            name: replace(
                bundle,
                records=[
                    replace(record, matrix=record.matrix.to(args.device))
                    for record in bundle.records
                ],
            )
            for name, bundle in bundles.items()
        }
    build_seconds = time.perf_counter() - build_start
    matrix_count = sum(len(bundle.records) for bundle in bundles.values())
    print(
        f"preset={args.preset} shape={asdict(shape)} targets={list(targets)} "
        f"matrices={matrix_count} (built in {build_seconds:.2f}s)"
    )

    functions = _stage_functions(bundles, config)
    stages: dict[str, dict[str, Any]] = {}
    for stage in args.stages:
        profiler = cProfile.Profile() if args.profile else None
        if profiler:
            profiler.enable()
        durations = _time(functions[stage], args.repeat, args.warmup)
        if profiler:
            profiler.disable()
        median = statistics.median(durations)
        stages[stage] = {"median_s": median, "runs_s": durations}
        print(f"{stage:14s} {median:10.3f} s")
        if profiler:
            pstats.Stats(profiler, stream=sys.stdout).sort_stats("cumulative").print_stats(
                r"tensor_spectra", 15
            )

    report = {
        "preset": args.preset,
        "shape": asdict(shape),
        "targets": list(targets),
        "overrides": args.override,
        "matrix_count": matrix_count,
        "repeat": args.repeat,
        "device": args.device,
        "environment": _environment(),
        "stages": stages,
    }
    if args.compare:
        baseline = json.loads(args.compare.read_text())
        if baseline.get("shape") != report["shape"] or baseline.get("targets") != list(targets):
            print("warning: baseline was produced with a different shape or target set")
        print(f"\n{'stage':14s} {'baseline':>10s} {'current':>10s} {'speedup':>8s}")
        for stage, current in stages.items():
            previous = baseline.get("stages", {}).get(stage)
            if previous is None:
                continue
            before, after = previous["median_s"], current["median_s"]
            speedup = before / after if after > 0 else float("inf")
            print(f"{stage:14s} {before:10.3f} {after:10.3f} {speedup:7.2f}x")
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(report, indent=2) + "\n")
        print(f"saved {args.save}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
