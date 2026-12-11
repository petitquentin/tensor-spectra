"""Full analysis of one model: complementary runs, then every figure in one folder (``full``).

Some analyses cannot share a run (pre- and post-RoPE captures, per-head and per-layer
matrices), so a full analysis is a set of variants, each an ordinary run written under
``<out>/runs/<variant>/``. Targets the model does not support are dropped from each variant
(checked on a weightless skeleton of the model), and a variant left without the targets it
needs is skipped. Figures, pgfplots tables and an HTML index are rendered from the results.
"""

from __future__ import annotations

import copy
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, get_args

from pydantic import ValidationError

from tensor_spectra.config import (
    ConfigError,
    TargetName,
    TensorSpectraConfig,
    apply_overrides,
    dump_config,
    load_config,
)
from tensor_spectra.extraction import default_registry
from tensor_spectra.logging import result_path
from tensor_spectra.models import describe, load_model_skeleton
from tensor_spectra.pipeline.run import run_pipeline

ALL_TARGETS: tuple[str, ...] = get_args(TargetName)
_QKV = ("kv_cache.K", "kv_cache.V", "queries.Q")
_ROTATED = {"kv_cache.K", "queries.Q"}

FULL_VARIANTS: dict[str, str] = {
    "main": "every supported target per head, post-RoPE: spectra, offsets, cross-layer "
    "similarity, low-rank/quantization/combined curves, whitening, attention-aware errors",
    "pre_rope": "keys and queries captured before RoPE: pre- vs post-RoPE spectra and "
    "attention-aware errors of keys approximated before rotation",
    "layer": "K, V, Q with the heads of each layer side by side (one matrix per layer)",
    "layer_group": "K, V, Q with groups of 4 consecutive layers stacked (one matrix per group)",
}

DEFAULT_SEQUENCE_LENGTHS = (256, 1024)
DEFAULT_N_SAMPLES = 2
LAYER_GROUP_SIZE = 4


@dataclass(slots=True)
class FullVariant:
    """One planned run of a full analysis."""

    name: str
    description: str
    targets: list[str] = field(default_factory=list)
    dropped: dict[str, str] = field(default_factory=dict)
    """Targets left out, with the reason (unsupported by the model, or deselected)."""
    config: TensorSpectraConfig | None = None
    skipped: str | None = None
    """Why the variant does not run at all."""


@dataclass(slots=True)
class FullAnalysisOutcome:
    output_dir: Path
    variants: list[FullVariant]
    results: dict[str, Path]
    errors: dict[str, str]
    index: Path | None
    figure_count: int


def _merge(base: dict[str, Any], update: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _common_settings(
    runs_dir: Path, sequence_lengths: Sequence[int], n_samples: int
) -> dict[str, Any]:
    """Settings shared by every variant: everything the figures can draw is stored."""
    return {
        "output": {"dir": str(runs_dir), "verbosity": "spectra", "save_sidecar_npz": True},
        "data": {"sequence_lengths": list(sequence_lengths), "n_samples": n_samples},
        "analysis": {
            "granularity": "per_unit",
            # Coherence (a scalar drawn against depth) needs the singular vectors; they are
            # not kept at spectra verbosity.
            "compute_singular_vectors": True,
            "sigma_ratios": [2, 10, 32, 128],
            "offset": {"enabled": True, "centered_spectrum": True},
        },
        "cross_layer": {
            "measures": ["cka", "principal_angles", "spectral_divergence", "procrustes", "raw"],
        },
        "approximation": {"combined": {"occupied_levels": True}},
    }


def _variant_settings(name: str, targets: Sequence[str]) -> dict[str, Any]:
    """Variant-specific settings; dependent analyses follow the targets kept."""
    selected = set(targets)
    attends = "queries.Q" in selected and bool(selected & {"kv_cache.K", "kv_cache.V"})
    settings: dict[str, Any] = {"run_name": name, "targets": {"selected": list(targets)}}
    if name == "main":
        # Attention probabilities only have a truncated (randomized) spectrum.
        approximated = [target for target in targets if target != "attention_probs"]
        settings["approximation"] = {
            "enabled": bool(approximated),
            "targets": approximated or None,
            "low_rank": {"whiten": "queries.Q" in selected},
            "attention_aware": {"enabled": attends},
        }
    elif name == "pre_rope":
        settings["targets"].update(
            kv_cache={"source": "hooks", "rope": "pre"}, queries={"rope": "pre"}
        )
        keys = "kv_cache.K" in selected
        settings["analysis"] = {"rope_comparison": keys or "queries.Q" in selected}
        settings["approximation"] = {
            "attention_aware": {"enabled": attends and keys}
            | ({"key_space": "pre_rope"} if keys else {})
        }
    else:
        settings["analysis"] = {"compose": name, "layer_group_size": LAYER_GROUP_SIZE}
    return settings


def _candidates(name: str) -> tuple[str, ...]:
    return ALL_TARGETS if name == "main" else _QKV


def _validate(name: str, data: dict[str, Any]) -> TensorSpectraConfig:
    try:
        return TensorSpectraConfig.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(f"invalid configuration for full-analysis run '{name}':\n{exc}") from exc


def plan_full_analysis(
    model_id: str,
    output_dir: str | Path,
    *,
    revision: str | None = None,
    overrides: Sequence[str] = (),
    sequence_lengths: Sequence[int] = DEFAULT_SEQUENCE_LENGTHS,
    n_samples: int = DEFAULT_N_SAMPLES,
    variants: Sequence[str] | None = None,
    targets: Sequence[str] | None = None,
) -> list[FullVariant]:
    """Plan the runs of a full analysis without loading weights.

    ``overrides`` are ``--dotted.path VALUE`` tokens applied to every run after the full
    analysis settings (e.g. ``--model.dtype float32``). ``targets`` restricts every run to
    those targets.
    """
    names = list(variants) if variants is not None else list(FULL_VARIANTS)
    unknown = [name for name in names if name not in FULL_VARIANTS]
    if unknown:
        raise ConfigError(
            f"unknown full-analysis runs: {', '.join(unknown)}; choose from "
            f"{', '.join(FULL_VARIANTS)}"
        )
    if targets is not None:
        invalid = sorted(set(targets) - set(ALL_TARGETS))
        if invalid:
            raise ConfigError(f"unknown targets: {', '.join(invalid)}")
    revision = load_config(model_id=model_id, revision=revision).model.revision
    runs_dir = Path(output_dir) / "runs"
    common = _common_settings(runs_dir, sequence_lengths, n_samples)
    common["model"] = {"hf_id": model_id, "revision": revision}

    def build(name: str, selected: Sequence[str]) -> TensorSpectraConfig:
        data = apply_overrides(_merge(common, _variant_settings(name, selected)), overrides)
        return _validate(name, data)

    skeleton = None
    plan: list[FullVariant] = []
    for name in names:
        variant = FullVariant(name, FULL_VARIANTS[name])
        candidates = list(_candidates(name))
        if targets is not None:
            variant.dropped.update(
                (target, "not requested") for target in candidates if target not in targets
            )
            candidates = [target for target in candidates if target in targets]
        if not candidates:
            variant.skipped = "none of its targets was requested"
        elif name == "pre_rope" and not _ROTATED & set(candidates):
            variant.skipped = "neither kv_cache.K nor queries.Q was requested"
        if variant.skipped is not None:
            plan.append(variant)
            continue
        config = build(name, candidates)
        if skeleton is None:
            skeleton = load_model_skeleton(config)
        if name == "layer_group":
            n_layers = describe(skeleton)["n_layers"]
            if n_layers < 2 * LAYER_GROUP_SIZE:
                variant.skipped = (
                    f"{n_layers} decoder layers make fewer than two groups of {LAYER_GROUP_SIZE}"
                )
                plan.append(variant)
                continue
        supported = []
        for target in candidates:
            status = default_registry.support(target, skeleton, config)
            if status.supported:
                supported.append(target)
            else:
                variant.dropped[target] = status.reason or "unsupported by this model"
        if name == "pre_rope" and not _ROTATED & set(supported):
            variant.skipped = "no pre-RoPE key or query capture is supported"
        elif not supported:
            variant.skipped = "no supported target"
        else:
            variant.targets = supported
            variant.config = build(name, supported) if supported != candidates else config
        plan.append(variant)
    return plan


def describe_plan(plan: Sequence[FullVariant]) -> dict[str, Any]:
    """JSON-ready view of a plan (for ``--dry-run`` and the report)."""
    described: dict[str, Any] = {}
    for variant in plan:
        entry: dict[str, Any] = {"description": variant.description}
        if variant.skipped is not None:
            entry["skipped"] = variant.skipped
        else:
            assert variant.config is not None
            entry["targets"] = variant.targets
            entry["result"] = str(result_path(variant.config))
        if variant.dropped:
            entry["dropped_targets"] = variant.dropped
        described[variant.name] = entry
    return described


def _existing_results(output_dir: Path, names: Sequence[str]) -> dict[str, Path]:
    found = {}
    for name in names:
        path = output_dir / "runs" / name / "result.json"
        if path.is_file():
            found[name] = path
    return found


def run_full_analysis(
    model_id: str | None,
    output_dir: str | Path,
    *,
    revision: str | None = None,
    overrides: Sequence[str] = (),
    sequence_lengths: Sequence[int] = DEFAULT_SEQUENCE_LENGTHS,
    n_samples: int = DEFAULT_N_SAMPLES,
    variants: Sequence[str] | None = None,
    targets: Sequence[str] | None = None,
    formats: Sequence[str] = ("png",),
    dpi: int = 150,
    resume: bool = False,
    skip_existing: bool = False,
    figures_only: bool = False,
) -> FullAnalysisOutcome:
    """Run every planned variant, then render all figures, tables and ``index.html``.

    A variant that fails is reported and the others still run. ``figures_only`` renders the
    results already under ``<output_dir>/runs`` without loading the model.
    """
    root = Path(output_dir)
    names = list(variants) if variants is not None else list(FULL_VARIANTS)
    plan: list[FullVariant] = []
    errors: dict[str, str] = {}
    if figures_only:
        results = _existing_results(root, names)
        if not results:
            raise FileNotFoundError(f"no full-analysis result under {root / 'runs'}")
    else:
        if model_id is None:
            raise ConfigError("a full analysis needs a model ID")
        plan = plan_full_analysis(
            model_id,
            root,
            revision=revision,
            overrides=overrides,
            sequence_lengths=sequence_lengths,
            n_samples=n_samples,
            variants=names,
            targets=targets,
        )
        results = {}
        runnable = [variant for variant in plan if variant.config is not None]
        for position, variant in enumerate(runnable, start=1):
            assert variant.config is not None
            print(f"[full {position}/{len(runnable)}] {variant.name}: {', '.join(variant.targets)}")
            dump_config(variant.config, root / "configs" / f"{variant.name}.yaml")
            try:
                outcome = run_pipeline(variant.config, skip_existing=skip_existing, resume=resume)
            except Exception as exc:
                errors[variant.name] = f"{type(exc).__name__}: {exc}"
                print(f"Full-analysis run {variant.name} failed: {exc}", file=sys.stderr)
                continue
            results[variant.name] = outcome.output_path
        for variant in plan:
            if variant.skipped is not None:
                print(f"[full] {variant.name} skipped: {variant.skipped}")

    from tensor_spectra.viz.report import render_report, write_index

    print(f"Rendering figures of {', '.join(results)} into {root}")
    report = render_report(results, root, formats=formats, dpi=dpi)
    summary: dict[str, Any] = {
        "title": f"TensorSpectra full analysis: {model_id or root.name}",
        "runs": describe_plan(plan) if plan else {name: {} for name in results},
    }
    for name, path in results.items():
        summary["runs"].setdefault(name, {})["result"] = path.relative_to(root).as_posix()
    for name, error in errors.items():
        summary["runs"][name]["error"] = error
    if plan:
        first = next((variant.config for variant in plan if variant.config is not None), None)
        if first is not None:
            summary["revision"] = first.model.revision
            summary["sequence_lengths"] = list(first.data.sequence_lengths)
            summary["n_samples"] = first.data.n_samples
            summary["benchmark"] = f"{first.data.benchmark} ({', '.join(first.data.tasks)})"
    index = write_index(root, summary, report)
    print(f"Wrote {report.figure_count} figures and {index}")
    return FullAnalysisOutcome(root, plan, results, errors, index, report.figure_count)
