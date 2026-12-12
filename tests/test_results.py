"""Real analysis outputs must match the TypedDicts in tensor_spectra.results."""

from __future__ import annotations

import types
from typing import Any, Union, get_args, get_origin, get_type_hints, is_typeddict

import pytest
import torch

from tensor_spectra.analysis import run
from tensor_spectra.config import load_config
from tensor_spectra.results import AnalysisResult, SpectralMetrics
from tensor_spectra.spectral import SpectralOptions, analyze_matrix, analyze_spectrum
from tensor_spectra.testing import ALL_TARGETS, synthetic_bundles

CONFIG_PATH = "tests/configs/tiny.yaml"


def _check(value: Any, annotation: Any, path: str) -> None:
    """Recursively check ``value`` against ``annotation`` (TypedDicts, unions, containers)."""
    if annotation is Any:
        return
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        options = get_args(annotation)
        errors = []
        for option in options:
            try:
                _check(value, option, path)
                return
            except AssertionError as exc:
                errors.append(str(exc))
        raise AssertionError(f"{path}: {value!r} matches none of {options}: {errors}")
    if annotation is type(None):
        assert value is None, f"{path}: expected None, got {type(value).__name__}"
        return
    if is_typeddict(annotation):
        assert isinstance(value, dict), f"{path}: expected dict for {annotation.__name__}"
        hints = get_type_hints(annotation)
        missing = annotation.__required_keys__ - value.keys()
        unexpected = value.keys() - hints.keys()
        assert not missing, f"{path}: {annotation.__name__} missing keys {sorted(missing)}"
        assert not unexpected, f"{path}: {annotation.__name__} unexpected {sorted(unexpected)}"
        for key, item in value.items():
            _check(item, hints[key], f"{path}.{key}")
        return
    if origin is dict:
        key_type, value_type = get_args(annotation)
        assert isinstance(value, dict), f"{path}: expected dict"
        for key, item in value.items():
            _check(key, key_type, f"{path}<key>")
            _check(item, value_type, f"{path}[{key!r}]")
        return
    if origin is list:
        (item_type,) = get_args(annotation)
        assert isinstance(value, list), f"{path}: expected list, got {type(value).__name__}"
        for index, item in enumerate(value):
            _check(item, item_type, f"{path}[{index}]")
        return
    if annotation is float:
        assert isinstance(value, (int, float)) and not isinstance(value, bool), path
        return
    if annotation is int:
        assert isinstance(value, int) and not isinstance(value, bool), path
        return
    if annotation is torch.Tensor:
        assert isinstance(value, torch.Tensor), path
        return
    assert isinstance(value, annotation), f"{path}: expected {annotation}, got {type(value)}"


@pytest.mark.parametrize(
    "options",
    [
        SpectralOptions(),
        SpectralOptions(
            compute_singular_vectors=True,
            per_row_value_stats=True,
            per_col_value_stats=True,
            decay_type="exponential",
        ),
        SpectralOptions(per_row_norms=False, per_col_norms=False),
    ],
)
def test_spectral_metrics_match_typed_dict(options: SpectralOptions) -> None:
    generator = torch.Generator().manual_seed(0)
    for matrix in (
        torch.randn(16, 6, generator=generator),
        torch.zeros(4, 4),
        torch.full((3, 3), float("inf")),
    ):
        _check(analyze_matrix(matrix, options), SpectralMetrics, "$")
    _check(analyze_spectrum([3.0, 2.0, 1.0], (8, 6), options), SpectralMetrics, "$")


OFFSET_OPTIONS = ["--analysis.offset.enabled", "true", "--analysis.sigma_ratios", "[2, 10]"]


@pytest.mark.parametrize("granularity", ["per_unit", "per_layer", "per_model"])
@pytest.mark.parametrize(
    "extra", [[], OFFSET_OPTIONS, [*OFFSET_OPTIONS, "--analysis.compose", "layer"]]
)
def test_analysis_result_matches_typed_dict(granularity: str, extra: list[str]) -> None:
    config = load_config(
        CONFIG_PATH,
        [
            "--targets.selected",
            "[" + ", ".join(ALL_TARGETS) + "]",
            "--analysis.granularity",
            granularity,
            "--analysis.compute_singular_vectors",
            "true",
            "--approximation.attention_aware.enabled",
            "true",
            *extra,
        ],
    )
    result = run(synthetic_bundles("golden", targets=ALL_TARGETS), config)
    _check(result, AnalysisResult, "$")
    if extra and granularity == "per_unit":
        unit = result["targets"]["kv_cache.K"]["layers"][0]["units"][0]
        assert {"offset", "centered_spectrum", "sigma_ratios"} <= unit.keys()
        assert "offset" not in result["targets"]["attention_probs"]["layers"][0]["units"][0]
        weight = result["targets"]["weights.up_proj"]["layers"][0]["units"][0]
        assert weight["offset"]["bias"]["norm"] > 0


@pytest.mark.parametrize("verbosity", ["summary", "spectra", "full"])
def test_unit_results_follow_verbosity(verbosity: str) -> None:
    config = load_config(
        CONFIG_PATH,
        [
            "--output.verbosity",
            verbosity,
            "--analysis.compute_singular_vectors",
            "true",
        ],
    )
    result = run(synthetic_bundles("golden", targets=("kv_cache.K",)), config)
    _check(result, AnalysisResult, "$")
    unit = result["targets"]["kv_cache.K"]["layers"][0]["units"][0]
    assert ("singular_values" in unit) == (verbosity != "summary")
    assert ("singular_vectors" in unit) == (verbosity == "full")
    assert ("matrix" in unit) == (verbosity == "full")


def test_checker_rejects_drift() -> None:
    metrics = analyze_matrix(torch.eye(3))
    with pytest.raises(AssertionError, match="missing keys"):
        _check({k: v for k, v in metrics.items() if k != "rank"}, SpectralMetrics, "$")
    with pytest.raises(AssertionError, match="unexpected"):
        _check({**metrics, "new_metric": 1.0}, SpectralMetrics, "$")
