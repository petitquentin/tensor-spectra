"""End-to-end TensorSpectra analysis for TinyLlama.

This example is intentionally more complete than the short KV-cache examples:

1. Resolve an immutable Hugging Face checkpoint revision.
2. Build a typed TensorSpectra configuration in Python.
3. Run synthetic benchmark extraction over TinyLlama.
4. Compute spectral summaries for the selected tensor targets.
5. Write the schema-valid result JSON/NPZ files to a sequence-length-scoped directory.
6. Render the complete applicable static PNG catalogue and optional cross-run comparison.

Run from the repository root, for example:

    uv run python examples/tinyllama_spectra_analysis.py --sequence-lengths 64,128

The first run resolves the current `main` branch to a commit SHA. For a fully
reproducible rerun, pass the printed SHA back with `--revision`. Different
sequence-length lists receive different output suffixes and cannot overwrite
one another unless `--flat-output` is explicitly requested.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

from tensor_spectra.config import TensorSpectraConfig, config_hash, dump_config
from tensor_spectra.pipeline import dry_run_plan, run_pipeline
from tensor_spectra.viz import ViewFilters, load_results, render_figures

DEFAULT_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
DEFAULT_TARGETS = "kv_cache.K,kv_cache.V,queries.Q,hidden_states"
DEFAULT_FIGURES = (
    "spectra,singular_values_depth,condition_number_depth,metric_depth,layer_spectra,"
    "rank_depth,rank_length,heatmap,norms,inter_layer,target_comparison"
)
COMMIT_RE = re.compile(r"^[0-9a-fA-F]{40}$")


def _csv(value: str) -> list[str]:
    """Parse a comma-separated CLI value while ignoring accidental empty fields."""
    return [part.strip() for part in value.split(",") if part.strip()]


def _positive_csv_ints(value: str) -> list[int]:
    """Parse positive sequence lengths such as `64,128,256`."""
    lengths = [int(part) for part in _csv(value)]
    if not lengths or any(length <= 0 for length in lengths):
        raise argparse.ArgumentTypeError("sequence lengths must be positive integers")
    if len(lengths) != len(set(lengths)):
        raise argparse.ArgumentTypeError("sequence lengths must not contain duplicates")
    return lengths


def sequence_length_tag(lengths: list[int]) -> str:
    """Return a readable, collision-resistant tag for one sequence-length sweep."""
    normalized = sorted(set(lengths))
    if not normalized:
        raise ValueError("at least one sequence length is required")
    joined = "-".join(str(length) for length in normalized)
    if len(normalized) <= 4:
        return f"s{joined}"
    digest = hashlib.sha256(",".join(map(str, normalized)).encode()).hexdigest()[:8]
    return f"s{normalized[0]}-to-{normalized[-1]}-n{len(normalized)}-{digest}"


def _with_tag(value: str, tag: str) -> str:
    return value if value.endswith(f"-{tag}") else f"{value}-{tag}"


def _tagged_directory(path: Path, tag: str) -> Path:
    return path if path.name.endswith(f"-{tag}") else path.with_name(f"{path.name}-{tag}")


def resolve_revision(model_id: str, revision: str | None) -> str:
    """Return a 40-character commit SHA for the requested model revision.

    TensorSpectra requires pinned model/tokenizer revisions so the numerical
    output can be reproduced later. Passing no revision resolves `main` once.
    Passing a branch or tag resolves that name once as well.
    """
    if revision and COMMIT_RE.fullmatch(revision):
        return revision

    requested_revision = revision or "main"
    model_info = HfApi().model_info(model_id, revision=requested_revision)
    if model_info.sha is None:
        raise RuntimeError(f"Hugging Face did not return a commit SHA for {model_id}")

    print(f"Resolved {model_id}@{requested_revision} to immutable commit {model_info.sha}")
    print("Reuse it later with: --revision", model_info.sha)
    return model_info.sha


def build_config(args: argparse.Namespace, revision: str) -> TensorSpectraConfig:
    """Create one validated TensorSpectra configuration from CLI arguments."""
    sequence_lengths = args.sequence_lengths
    targets = _csv(args.targets)
    run_name = args.run_name
    if not args.flat_output:
        run_name = _with_tag(run_name, sequence_length_tag(sequence_lengths))

    # Keep defaults modest enough for a laptop/GPU workstation while still
    # producing useful depth, length, spectrum, heatmap, and norm views.
    return TensorSpectraConfig.model_validate(
        {
            "seed": args.seed,
            "run_name": run_name,
            "output": {
                "dir": str(args.output_dir),
                "verbosity": args.output_verbosity,
                "save_sidecar_npz": True,
                "float_precision": 6,
            },
            "model": {
                "hf_id": args.model,
                "revision": revision,
                "dtype": args.dtype,
                "device_map": args.device_map,
                "attn_implementation": args.attn_implementation,
                "trust_remote_code": False,
            },
            "targets": {
                "selected": targets,
                "kv_cache": {
                    "source": "past_key_values",
                    "rope": "post",
                    "expand_gqa": args.expand_gqa,
                },
                "queries": {"rope": "post"},
                "hidden_states": {"include_embeddings": args.include_embeddings},
                "mlp_activations": {"point": args.mlp_point},
                "attention_probs": {
                    "max_sequence_length": max(sequence_lengths),
                    "svd": "randomized",
                    "top_k": args.attention_top_k,
                },
                "weights": {"per_head_split": True},
            },
            "data": {
                "benchmark": "synthetic",
                "task": "tinyllama-spectra",
                "sequence_lengths": sequence_lengths,
                "n_samples": args.n_samples,
                "force_exact_length": True,
                "synthetic_mode": args.synthetic_mode,
            },
            "analysis": {
                "granularity": args.granularity,
                "compute_singular_vectors": args.compute_singular_vectors,
                "top_k_vectors": args.top_k_vectors,
                "numerical_rank_tol_rel": [1.0e-1, 1.0e-2, 1.0e-3],
                "energy_thresholds": [0.90, 0.95, 0.99],
                "decay_fit": {"type": "power_law", "index_range": [1, None]},
                "per_row_norms": True,
                "per_col_norms": True,
                "per_row_value_stats": args.per_row_value_stats,
                "per_col_value_stats": args.per_col_value_stats,
                "cross_unit_principal_angles": args.cross_unit_principal_angles,
                "cross_layer_summary": True,
            },
            "cross_layer": {
                "enabled": args.cross_layer,
                "targets": None,
                "measures": ["cka", "principal_angles", "spectral_divergence"],
                "granularity": "per_layer",
                "top_k_subspace": 16,
                "per_unit_matching": "hungarian",
                "clustering": {
                    "method": "agglomerative",
                    "metric": "cka",
                    "linkage": "average",
                    "select_k": "silhouette",
                },
            },
            # Approximation is useful but more expensive; this example focuses
            # on spectra by default. Enable it with `--approximation`.
            "approximation": {
                "enabled": args.approximation,
                "targets": None,
                "low_rank": {
                    "ranks": [4, 8, 16, 32],
                    "error_norms": ["frobenius", "spectral"],
                    "whiten": False,
                    "per_row_error": False,
                },
                "quantization": {
                    "bits": [2, 4, 8],
                    "scheme": "affine",
                    "granularity": "per_col",
                    "group_size": 128,
                    "clip_percentile": None,
                },
                "combined": {
                    "enabled": args.combined_approximation,
                    "budgets_bits_per_value": [1.0, 2.0, 4.0],
                    "occupied_levels": args.combined_approximation,
                },
                "attention_aware": {"enabled": args.attention_aware},
            },
        }
    )


def write_resolved_config(config: TensorSpectraConfig) -> Path:
    """Save the exact config used by the run next to the result document."""
    path = config.output.dir / config.run_name / "resolved-config.yaml"
    dump_config(config, path)
    return path


@dataclass(frozen=True)
class FigurePlan:
    """Where and which figures the example renders (figures are not part of the run config)."""

    out_dir: Path
    only: list[str]
    dpi: int


def figure_plan(args: argparse.Namespace) -> FigurePlan:
    """Resolve the figure directory (scoped by sequence length) and the figure list."""
    figures = _csv(args.figures)
    if args.approximation:
        # occupied_levels is drawn when --combined-approximation stores the levels.
        figures.extend(name for name in ("approximation", "occupied_levels") if name not in figures)
    out_dir = args.figure_dir
    if not args.flat_output:
        out_dir = _tagged_directory(out_dir, sequence_length_tag(args.sequence_lengths))
    return FigurePlan(out_dir=out_dir, only=figures, dpi=args.dpi)


def render_configured_figures(
    config: TensorSpectraConfig, plan: FigurePlan, result_path: Path
) -> list[Path]:
    """Render the planned figures of one run."""
    runs = load_results([result_path])
    filters = ViewFilters(targets=frozenset(config.targets.selected))
    return render_figures(
        runs, plan.out_dir, format="png", only=plan.only, filters=filters, dpi=plan.dpi
    )


def related_result_paths(output_dir: Path, base_run_name: str, current: Path) -> list[Path]:
    """Discover preserved length-scoped results belonging to the same example run."""
    candidates = set(output_dir.glob(f"{base_run_name}-s*/result.json"))
    candidates.add(current)
    return sorted(path.resolve() for path in candidates if path.is_file())


def render_aggregate_figures(
    args: argparse.Namespace, config: TensorSpectraConfig, plan: FigurePlan, result_path: Path
) -> list[Path]:
    """Render comparison figures over all existing sequence-length runs in the family."""
    paths = related_result_paths(args.output_dir, args.run_name, result_path)
    if len(paths) < 2:
        return []
    destination = args.figure_dir.with_name(f"{args.figure_dir.name}-combined")
    return render_figures(
        load_results(paths),
        destination,
        format="png",
        only=plan.only,
        filters=ViewFilters(targets=frozenset(config.targets.selected)),
        dpi=plan.dpi,
    )


def parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run an end-to-end TinyLlama tensor spectra analysis."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID")
    parser.add_argument(
        "--revision",
        help="Exact 40-char commit SHA, branch, or tag. Omit to resolve main once.",
    )
    parser.add_argument("--run-name", default="tinyllama-spectra-e2e")
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--figure-dir", type=Path, default=Path("figures/tinyllama-spectra-e2e"))
    parser.add_argument("--sequence-lengths", type=_positive_csv_ints, default=[64, 128])
    parser.add_argument("--n-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--targets",
        default=DEFAULT_TARGETS,
        help=f"Comma-separated targets. Default: {DEFAULT_TARGETS}",
    )
    parser.add_argument(
        "--figures",
        default=DEFAULT_FIGURES,
        help=f"Comma-separated figure names. Default: {DEFAULT_FIGURES}",
    )
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="Transformers device map, for example auto, cuda, mps, or cpu.",
    )
    parser.add_argument(
        "--attn-implementation",
        choices=("eager", "sdpa", "flash_attention_2"),
        default="sdpa",
    )
    parser.add_argument(
        "--synthetic-mode",
        choices=("natural", "repeated", "random"),
        default="natural",
        help="Synthetic token source used for the benchmark samples.",
    )
    parser.add_argument(
        "--granularity",
        choices=("per_unit", "per_layer", "per_model"),
        default="per_unit",
        help="Use per_unit for head-level figures; coarser modes reduce output size.",
    )
    parser.add_argument(
        "--output-verbosity",
        choices=("summary", "spectra", "full"),
        default="spectra",
        help="Use full to retain raw matrices and singular vectors in the NPZ sidecar.",
    )
    parser.add_argument(
        "--mlp-point",
        choices=("pre_activation", "post_activation", "down_proj_in"),
        default="post_activation",
    )
    parser.add_argument("--attention-top-k", type=int, default=32)
    parser.add_argument("--top-k-vectors", type=int, default=16)
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--expand-gqa", action="store_true")
    parser.add_argument("--compute-singular-vectors", action="store_true")
    parser.add_argument("--cross-unit-principal-angles", action="store_true")
    parser.add_argument("--per-row-value-stats", action="store_true")
    parser.add_argument("--per-col-value-stats", action="store_true")
    parser.add_argument("--no-embeddings", dest="include_embeddings", action="store_false")
    parser.set_defaults(include_embeddings=True)
    parser.add_argument("--no-cross-layer", dest="cross_layer", action="store_false")
    parser.set_defaults(cross_layer=True)
    parser.add_argument("--approximation", action="store_true")
    parser.add_argument("--combined-approximation", action="store_true")
    parser.add_argument("--attention-aware", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Load/inspect only; do not analyze.")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument(
        "--flat-output",
        action="store_true",
        help="Do not append a sequence-length tag; this may overwrite another length run.",
    )
    parser.add_argument(
        "--aggregate-existing",
        action="store_true",
        help="Also render a combined catalogue from all preserved length runs with this base name.",
    )
    return parser


def main() -> int:
    args = parser().parse_args()
    if args.n_samples <= 0:
        raise SystemExit("--n-samples must be positive")
    if args.attention_top_k <= 0:
        raise SystemExit("--attention-top-k must be positive")
    if args.top_k_vectors <= 0:
        raise SystemExit("--top-k-vectors must be positive")
    if args.cross_unit_principal_angles and not args.compute_singular_vectors:
        raise SystemExit("--cross-unit-principal-angles requires --compute-singular-vectors")

    revision = resolve_revision(args.model, args.revision)
    config = build_config(args, revision)
    config_path = write_resolved_config(config)

    print(f"Config hash: {config_hash(config)}")
    print(f"Resolved config: {config_path}")

    if args.dry_run:
        print(json.dumps(dry_run_plan(config), indent=2, sort_keys=True))
        return 0

    outcome = run_pipeline(config, skip_existing=args.skip_existing)
    figure_paths: list[Path] = []
    aggregate_figure_paths: list[Path] = []
    if not args.no_figures:
        plan = figure_plan(args)
        figure_paths = render_configured_figures(config, plan, outcome.output_path)
        if args.aggregate_existing and not args.flat_output:
            aggregate_figure_paths = render_aggregate_figures(
                args, config, plan, outcome.output_path
            )

    summary: dict[str, Any] = {
        "result": str(outcome.output_path),
        "resolved_config": str(config_path),
        "successful_samples": outcome.successful_sample_count,
        "target_failures": outcome.failure_count,
        "figures": [str(path) for path in figure_paths],
        "aggregate_figures": [str(path) for path in aggregate_figure_paths],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
