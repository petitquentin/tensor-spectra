"""Golden-output regression tests guarding numerical behavior during refactors.

Synthetic scenarios run the full analysis stack (spectral engine, cross-layer
similarity/clustering, reconstruction and attention-aware approximation) on
deterministic bundles without a model. The end-to-end scenario runs the CLI on the
cached tiny Llama checkpoint. Regenerate intentionally changed outputs with
``TENSOR_SPECTRA_UPDATE_GOLDEN=1 uv run pytest tests/test_golden.py``.
"""

from __future__ import annotations

import pytest

from golden.harness import check_golden, diff, normalize
from tensor_spectra.analysis import run as analyze
from tensor_spectra.config import TensorSpectraConfig, load_config
from tensor_spectra.testing import ALL_TARGETS, synthetic_bundles

CONFIG_PATH = "tests/configs/tiny.yaml"
TINY_MODEL = "hf-internal-testing/tiny-random-LlamaForCausalLM"
TINY_REVISION = "9fb191250dd56d0ba7ec9785a025ed29c03d5998"


def _yaml_list(values: tuple[str, ...] | list[str]) -> str:
    return "[" + ", ".join(values) + "]"


SCENARIOS: dict[str, tuple[tuple[str, ...], list[str]]] = {
    # Default-like settings with every target and every cross-layer measure.
    "analysis_default": (
        ALL_TARGETS,
        [
            "--targets.selected",
            _yaml_list(ALL_TARGETS),
            "--analysis.compute_singular_vectors",
            "true",
            "--cross_layer.measures",
            "[cka, principal_angles, spectral_divergence, procrustes, raw]",
            "--approximation.attention_aware.enabled",
            "true",
        ],
    ),
    # Alternative code paths: per-unit Hungarian matching, grouped symmetric clipped
    # quantization, whitened low rank with per-row errors, full attention SVD, etc.
    "analysis_variants": (
        ("kv_cache.K", "kv_cache.V", "queries.Q", "attention_probs"),
        [
            "--targets.selected",
            "[kv_cache.K, kv_cache.V, queries.Q, attention_probs]",
            "--targets.attention_probs.svd",
            "full",
            "--analysis.granularity",
            "per_layer",
            "--analysis.decay_fit.type",
            "exponential",
            "--analysis.per_row_value_stats",
            "true",
            "--analysis.per_col_value_stats",
            "true",
            "--cross_layer.granularity",
            "per_unit",
            "--cross_layer.measures",
            "[cka, principal_angles, spectral_divergence]",
            "--cross_layer.clustering.linkage",
            "complete",
            "--cross_layer.clustering.select_k",
            "fixed",
            "--cross_layer.clustering.fixed_k",
            "2",
            "--approximation.low_rank.whiten",
            "true",
            "--approximation.low_rank.per_row_error",
            "true",
            "--approximation.quantization.scheme",
            "symmetric",
            "--approximation.quantization.granularity",
            "per_group",
            "--approximation.quantization.clip_percentile",
            "99",
            "--approximation.attention_aware.enabled",
            "true",
        ],
    ),
    "analysis_per_row_quant": (
        ("kv_cache.K", "kv_cache.V"),
        [
            "--targets.selected",
            "[kv_cache.K, kv_cache.V]",
            "--analysis.granularity",
            "per_model",
            "--cross_layer.per_unit_matching",
            "identity",
            "--cross_layer.granularity",
            "per_unit",
            "--approximation.quantization.granularity",
            "per_row",
            "--approximation.quantization.clip_percentile",
            "99.5",
        ],
    ),
}


def _config(overrides: list[str]) -> TensorSpectraConfig:
    return load_config(CONFIG_PATH, overrides)


@pytest.mark.parametrize("scenario", sorted(SCENARIOS))
def test_synthetic_analysis_matches_golden(scenario: str) -> None:
    targets, overrides = SCENARIOS[scenario]
    config = _config(overrides)
    result = analyze(synthetic_bundles("golden", targets=targets, seed=config.seed), config)
    check_golden(scenario, result)


def test_synthetic_analysis_is_deterministic() -> None:
    targets, overrides = SCENARIOS["analysis_default"]
    config = _config(overrides)
    first = analyze(synthetic_bundles("golden", targets=targets), config)
    second = analyze(synthetic_bundles("golden", targets=targets), config)
    assert diff(normalize(first), normalize(second)) == []


def _tiny_model_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:  # pragma: no cover - dependency is declared
        return False
    found = try_to_load_from_cache(TINY_MODEL, "config.json", revision=TINY_REVISION)
    return isinstance(found, str)


@pytest.mark.skipif(not _tiny_model_cached(), reason="tiny Llama checkpoint is not cached")
def test_end_to_end_cli_matches_golden(tmp_path, monkeypatch) -> None:
    from tensor_spectra.cli import runner
    from tensor_spectra.logging import read

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    overrides = [
        "--output.dir",
        str(tmp_path),
        "--run_name",
        "golden-e2e",
        "--output.save_sidecar_npz",
        "false",
        "--targets.selected",
        "[kv_cache.K, kv_cache.V, queries.Q, hidden_states]",
        "--data.sequence_lengths",
        "[16]",
        "--data.n_samples",
        "1",
        "--approximation.attention_aware.enabled",
        "true",
    ]
    assert runner.main(["run", "--config", CONFIG_PATH, *overrides]) == 0
    document = read(tmp_path / "golden-e2e" / "result.json")
    check_golden(
        "cli_end_to_end",
        {"samples": document["samples"], "aggregates": document["aggregates"]},
    )


def test_golden_diff_detects_changes_and_tolerates_noise() -> None:
    expected = {"a": [1.0, 2, "inf"], "b": {"c": 0.5}}
    assert diff(expected, {"a": [1.0 + 1e-7, 2, "inf"], "b": {"c": 0.5}}) == []
    changed = diff(expected, {"a": [1.01, 3], "b": {"d": 0.5}})
    assert "$.a: length 3 != 2" in changed
    assert "$.b.c: missing in actual" in changed
    assert "$.b.d: unexpected in actual" in changed
    assert diff({"x": 1.0}, {"x": 1.001}) == ["$.x: 1.0 != 1.001"]
    # Ill-conditioned ratios are platform-sensitive: looser, but still bounded.
    assert diff({"condition_number": 1.0e5}, {"condition_number": 1.001e5}) == []
    assert diff({"condition_number": 1.0e5}, {"condition_number": 1.1e5}) != []
