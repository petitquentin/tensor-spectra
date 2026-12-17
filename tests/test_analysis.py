import math
from pathlib import Path

import numpy as np
import pytest
import torch

from tensor_spectra.analysis import estimate_result_bytes, principal_angles, run
from tensor_spectra.config import load_config
from tensor_spectra.extraction import MatrixRecord, TargetBundle, capture_targets
from tensor_spectra.models import describe, load_model_and_tokenizer

CONFIG_PATH = Path(__file__).parent / "configs" / "tiny.yaml"


def record(
    target: str,
    layer: int,
    unit: int | None,
    matrix: torch.Tensor,
    *,
    rows: str = "tokens",
    cols: str = "channels",
) -> MatrixRecord:
    return MatrixRecord(
        target=target,
        layer=layer,
        unit=unit,
        matrix=matrix.to(dtype=torch.float32),
        axes={"rows": rows, "cols": cols},  # type: ignore[typeddict-item]
        flags={"rope_applied": None, "hook_point": None},
    )


def bundle(
    target: str,
    records: list[MatrixRecord],
    *,
    static: bool = False,
) -> TargetBundle:
    first = records[0].matrix
    layers = {item.layer for item in records}
    return TargetBundle(
        target=target,
        static=static,
        records=records,
        meta={
            "n_layers": len(layers),
            "n_units": max(
                len([item for item in records if item.layer == layer]) for layer in layers
            ),
            "R": first.shape[0],
            "C": first.shape[1],
            "runtime_dtype": "float32",
            "kernel_forced": False,
        },
    )


def first_unit(result: dict[str, object], target: str) -> dict[str, object]:
    targets = result["targets"]
    return targets[target]["layers"][0]["units"][0]  # type: ignore[index,return-value]


def test_tiny_kv_bundles_produce_every_layer_and_unit() -> None:
    config = load_config(CONFIG_PATH)
    config.output.verbosity = "summary"
    model, _ = load_model_and_tokenizer(config)
    metadata = describe(model)
    captured = capture_targets(model, torch.tensor([[1, 2, 3, 4]]), config)

    result = run(captured, config)

    assert result["summary"] == {
        "target_count": 2,
        "matrix_count": 2 * metadata["n_layers"] * metadata["n_kv_heads"],
    }
    for target in ("kv_cache.K", "kv_cache.V"):
        layers = result["targets"][target]["layers"]
        assert len(layers) == metadata["n_layers"]
        assert all(len(layer["units"]) == metadata["n_kv_heads"] for layer in layers)
        for layer in layers:
            for unit in layer["units"]:
                assert unit["axes"] == {"rows": "tokens", "cols": "channels"}
                assert {"norms", "rank", "energy_rank", "decay"} <= unit.keys()


def test_target_agnostic_weights_semantics_flow_through_unchanged() -> None:
    config = load_config(CONFIG_PATH)
    weights = bundle(
        "weights.q_proj",
        [
            record(
                "weights.q_proj",
                0,
                None,
                torch.arange(6).reshape(3, 2),
                rows="out_dim",
                cols="in_dim",
            )
        ],
        static=True,
    )

    result = run([weights], config)
    unit = first_unit(result, "weights.q_proj")

    assert result["targets"]["weights.q_proj"]["static"] is True
    assert unit["axes"] == {"rows": "out_dim", "cols": "in_dim"}


def test_per_layer_aggregation_matches_numpy() -> None:
    config = load_config(CONFIG_PATH)
    matrices = bundle(
        "synthetic",
        [
            record("synthetic", 0, 0, torch.tensor([[1.0, 0.0], [0.0, 0.0]])),
            record("synthetic", 0, 1, torch.eye(2)),
        ],
    )

    result = run([matrices], config)
    summary = result["targets"]["synthetic"]["layers"][0]["layer_summary"]["rank.stable"]
    expected = np.asarray([1.0, 2.0])

    assert summary["mean"] == pytest.approx(expected.mean())
    assert summary["p99"] == pytest.approx(np.quantile(expected, 0.99))
    assert summary["count"] == 2
    assert summary["non_finite_count"] == 0


def test_principal_angle_limits() -> None:
    identity = torch.eye(4)
    first = identity[:, :2]
    identical = principal_angles(first, first)
    orthogonal = principal_angles(first, identity[:, 2:])

    torch.testing.assert_close(identical, torch.zeros(2), rtol=0, atol=1e-6)
    torch.testing.assert_close(
        orthogonal,
        torch.full((2,), math.pi / 2),
        rtol=0,
        atol=1e-6,
    )


def test_principal_angles_resolve_small_angles() -> None:
    # cos(1e-4) rounds to 1.0 in float32: an acos of float32 cosines would report 0.
    expected = torch.tensor([1e-4, 3e-2, 1.2], dtype=torch.float64)
    left = torch.zeros(6, 3, dtype=torch.float64)
    right = torch.zeros(6, 3, dtype=torch.float64)
    for index, angle in enumerate(expected):
        left[index, index] = 1.0
        right[index, index] = torch.cos(angle)
        right[index + 3, index] = torch.sin(angle)

    angles = principal_angles(left.float(), right.float())

    assert angles.dtype == torch.float32
    torch.testing.assert_close(angles.double(), expected, rtol=1e-6, atol=0)


def test_orchestrator_computes_cross_unit_angles_when_vectors_enabled() -> None:
    config = load_config(CONFIG_PATH)
    config.analysis.compute_singular_vectors = True
    config.analysis.top_k_vectors = 2
    identity = torch.eye(4)
    matrices = bundle(
        "synthetic",
        [
            record("synthetic", 0, 0, identity[:, :2]),
            record("synthetic", 0, 1, identity[:, 2:]),
        ],
    )

    result = run([matrices], config)
    cross_unit = result["targets"]["synthetic"]["cross_unit_principal_angles"]

    assert cross_unit["enabled"] is True
    assert cross_unit["by_layer"][0]["pair_count"] == 1
    assert cross_unit["by_layer"][0]["pairs"][0]["mean"] == pytest.approx(math.pi / 2)


def test_verbosity_controls_spectra_vectors_and_matrices() -> None:
    config = load_config(CONFIG_PATH)
    config.analysis.compute_singular_vectors = True
    matrices = bundle(
        "synthetic",
        [record("synthetic", 0, 0, torch.eye(3))],
    )

    config.output.verbosity = "summary"
    summary = first_unit(run([matrices], config), "synthetic")
    assert "singular_values" not in summary
    assert "singular_vectors" not in summary
    assert "matrix" not in summary

    config.output.verbosity = "spectra"
    spectra = first_unit(run([matrices], config), "synthetic")
    assert "singular_values" in spectra
    assert "singular_vectors" not in spectra
    assert "matrix" not in spectra

    config.output.verbosity = "full"
    full = first_unit(run([matrices], config), "synthetic")
    assert "singular_values" in full
    assert "singular_vectors" in full
    assert "matrix" in full


def test_optional_axis_value_statistics_flow_through_orchestration() -> None:
    config = load_config(CONFIG_PATH)
    config.analysis.per_row_value_stats = True
    config.analysis.per_col_value_stats = True
    matrices = bundle(
        "synthetic",
        [record("synthetic", 0, 0, torch.tensor([[1.0, -1.0], [0.0, 2.0]]))],
    )

    unit = first_unit(run([matrices], config), "synthetic")

    assert unit["row_value_stats"]["positive_count"].tolist() == [1, 1]
    assert unit["row_value_stats"]["negative_count"].tolist() == [1, 0]
    assert unit["col_value_stats"]["zero_count"].tolist() == [1, 0]


def test_layer_and_model_granularity_collapse_unit_detail() -> None:
    config = load_config(CONFIG_PATH)
    matrices = bundle(
        "synthetic",
        [
            record("synthetic", 0, 0, torch.eye(2)),
            record("synthetic", 0, 1, torch.eye(2)),
        ],
    )

    config.analysis.granularity = "per_layer"
    per_layer = run([matrices], config)["targets"]["synthetic"]
    assert "units" not in per_layer["layers"][0]
    assert "layer_summary" in per_layer["layers"][0]

    config.analysis.granularity = "per_model"
    per_model = run([matrices], config)["targets"]["synthetic"]
    assert "layers" not in per_model
    assert "model_summary" in per_model


def test_summary_result_stays_under_tiny_model_budget() -> None:
    config = load_config(CONFIG_PATH)
    config.output.verbosity = "summary"
    matrices = bundle(
        "synthetic",
        [
            record("synthetic", layer, unit, torch.randn(64, 8))
            for layer in range(4)
            for unit in range(4)
        ],
    )

    result = run([matrices], config)

    assert estimate_result_bytes(result) < 2 * 1024 * 1024


def _wide_bundle(target: str, *, layers: int = 3, rows: int = 160, cols: int = 224) -> TargetBundle:
    generator = torch.Generator().manual_seed(9)
    base = torch.randn(rows, cols, generator=generator)
    scales = torch.arange(1, cols + 1, dtype=torch.float32) ** -0.6
    return bundle(
        target,
        [
            record(
                target,
                layer,
                None,
                (base + 0.5 * torch.randn(rows, cols, generator=generator)) * scales,
            )
            for layer in range(layers)
        ],
    )


def _wide_config():
    config = load_config(CONFIG_PATH)
    config.targets.selected = ["hidden_states"]
    config.approximation.low_rank.ranks = [4, 8, 16, 32]
    config.approximation.combined.enabled = True
    config.cross_layer.top_k_subspace = 16
    return config


def test_cross_layer_and_approximation_share_one_decomposition_per_matrix(monkeypatch) -> None:
    from tensor_spectra.spectral import decomposition

    calls: list[tuple[tuple[int, ...], int]] = []
    original = decomposition.leading_svd64

    def counting(matrix: torch.Tensor, rank: int):
        calls.append((tuple(matrix.shape), rank))
        return original(matrix, rank)

    monkeypatch.setattr(decomposition, "leading_svd64", counting)
    run({"hidden_states": _wide_bundle("hidden_states")}, _wide_config())
    # One decomposition per layer, at the largest rank either stage needs.
    assert calls == [((160, 224), 32)] * 3


def test_gram_decompositions_reproduce_exact_svd_results(monkeypatch) -> None:
    from golden.harness import diff, normalize
    from tensor_spectra.spectral import decomposition

    bundles = {"hidden_states": _wide_bundle("hidden_states")}
    config = _wide_config()
    gram = run(bundles, config)
    monkeypatch.setattr(decomposition, "GRAM_MIN_SIDE", 10**9)
    exact = run(bundles, config)
    assert diff(normalize(exact), normalize(gram)) == []


def test_spectral_stage_reuses_the_shared_float64_decomposition(monkeypatch) -> None:
    from golden.harness import diff, normalize
    from tensor_spectra.spectral import engine

    bundles = {"hidden_states": _wide_bundle("hidden_states")}
    config = _wide_config()
    config.cross_layer.enabled = False
    svd_calls: list[int] = []
    original_svdvals = torch.linalg.svdvals

    def counting_svdvals(value: torch.Tensor) -> torch.Tensor:
        svd_calls.append(len(value))
        return original_svdvals(value)

    monkeypatch.setattr(engine.torch.linalg, "svdvals", counting_svdvals)
    shared = run(bundles, config)["targets"]["hidden_states"]
    assert svd_calls == []

    config.approximation.enabled = False
    fp32 = run(bundles, config)["targets"]["hidden_states"]
    assert svd_calls == [3]

    def units(result) -> list[dict]:
        return [
            {key: value for key, value in unit.items() if key != "analysis_dtype"}
            for layer in result["layers"]
            for unit in layer["units"]
        ]

    assert {unit["analysis_dtype"] for layer in shared["layers"] for unit in layer["units"]} == {
        "float64"
    }
    assert diff(normalize(units(fp32)), normalize(units(shared))) == []


def _heads(target: str, n_layers: int, n_units: int, *, seed: int) -> TargetBundle:
    generator = torch.Generator().manual_seed(seed)
    return bundle(
        target,
        [
            record(target, layer, unit, torch.randn(12, 4, generator=generator))
            for layer in range(n_layers)
            for unit in range(n_units)
        ],
    )


def test_compose_concatenates_heads_then_layers_and_drops_the_remainder() -> None:
    from tensor_spectra.analysis.compose import compose_bundle

    heads = _heads("kv_cache.K", n_layers=5, n_units=2, seed=3)
    matrix = {(item.layer, item.unit): item.matrix for item in heads.records}

    unchanged, description = compose_bundle(heads, "unit")
    assert unchanged is heads and description is None

    layers, description = compose_bundle(heads, "layer")
    assert [item.layer for item in layers.records] == [0, 1, 2, 3, 4]
    assert all(item.unit is None for item in layers.records)
    torch.testing.assert_close(
        layers.records[3].matrix, torch.cat([matrix[(3, 0)], matrix[(3, 1)]], dim=1)
    )
    assert layers.meta["n_units"] == 1 and layers.meta["C"] == 8
    assert description is not None and description["dropped_layers"] == []

    groups, description = compose_bundle(heads, "layer_group", 2)
    expected = torch.cat([matrix[(2, 0)], matrix[(2, 1)], matrix[(3, 0)], matrix[(3, 1)]], dim=1)
    torch.testing.assert_close(groups.records[1].matrix, expected)
    assert groups.meta["n_layers"] == 2 and groups.meta["C"] == 16
    assert description == {
        "mode": "layer_group",
        "group_size": 2,
        "units_per_layer": 2,
        "groups": [[0, 1], [2, 3]],
        "dropped_layers": [4],
    }


def test_composed_run_analyzes_whole_layers_and_keeps_other_targets_per_head() -> None:
    config = load_config(CONFIG_PATH)
    config.targets.selected = ["kv_cache.K", "attention_probs"]
    config.analysis.compose = "layer"
    config.output.verbosity = "spectra"
    keys = _heads("kv_cache.K", n_layers=3, n_units=2, seed=5)
    generator = torch.Generator().manual_seed(6)
    probabilities = bundle(
        "attention_probs",
        [
            record(
                "attention_probs",
                layer,
                unit,
                torch.softmax(torch.randn(12, 12, generator=generator), dim=-1),
                rows="query_tokens",
                cols="key_tokens",
            )
            for layer in range(3)
            for unit in range(2)
        ],
    )
    result = run({"kv_cache.K": keys, "attention_probs": probabilities}, config)

    composed = result["targets"]["kv_cache.K"]
    assert composed["composition"]["mode"] == "layer"
    assert composed["meta"]["n_units"] == 1 and composed["meta"]["C"] == 8
    layer_one = composed["layers"][1]["units"]
    assert len(layer_one) == 1 and layer_one[0]["unit"] is None
    concatenated = torch.cat([item.matrix for item in keys.records if item.layer == 1], dim=1)
    np.testing.assert_allclose(
        layer_one[0]["singular_values"],
        torch.linalg.svdvals(concatenated.double()).numpy(),
        rtol=1e-5,
    )
    assert [item["layer"] for item in composed["approximation"]["records"]] == [0, 1, 2]

    per_head = result["targets"]["attention_probs"]
    assert per_head["composition"]["mode"] == "unit"
    assert "query_tokens" in per_head["composition"]["reason"]
    assert len(per_head["layers"][0]["units"]) == 2


def test_attention_aware_stays_per_head_under_composition() -> None:
    config = load_config(CONFIG_PATH)
    config.targets.selected = ["queries.Q", "kv_cache.K", "kv_cache.V"]
    config.approximation.attention_aware.enabled = True
    config.approximation.low_rank.ranks = [1, 2]
    config.analysis.compose = "layer"
    bundles = {
        "queries.Q": _heads("queries.Q", n_layers=2, n_units=4, seed=7),
        "kv_cache.K": _heads("kv_cache.K", n_layers=2, n_units=2, seed=8),
        "kv_cache.V": _heads("kv_cache.V", n_layers=2, n_units=2, seed=9),
    }
    result = run(bundles, config)

    keys = result["targets"]["kv_cache.K"]
    assert keys["composition"]["mode"] == "layer"
    functional = keys["approximation"]["attention_aware"]
    assert functional["enabled"] is True
    assert len(functional["records"]) == 2 * 4
    assert {item["kv_unit"] for item in functional["records"]} == {0, 1}


def test_layer_groups_larger_than_the_target_fail_explicitly() -> None:
    from tensor_spectra.analysis.compose import CompositionError

    config = load_config(CONFIG_PATH)
    config.targets.selected = ["kv_cache.K"]
    config.analysis.compose = "layer_group"
    config.analysis.layer_group_size = 4
    with pytest.raises(CompositionError, match="exceeds the 3 layers"):
        run({"kv_cache.K": _heads("kv_cache.K", n_layers=3, n_units=2, seed=1)}, config)


def _offset_matrix(rows: int = 64, cols: int = 8, *, seed: int = 0) -> tuple[torch.Tensor, ...]:
    """``A = 1 b^T + X`` with a large bias ``b`` and a small zero-mean-ish ``X``."""
    generator = torch.Generator().manual_seed(seed)
    bias = 5 * torch.randn(cols, generator=generator, dtype=torch.float64)
    noise = 0.1 * torch.randn(rows, cols, generator=generator, dtype=torch.float64)
    return (noise + bias).to(torch.float32), bias.to(torch.float32), noise


def test_offset_diagnostics_recover_a_dominant_bias() -> None:
    from tensor_spectra.analysis.offset import offset_diagnostics
    from tensor_spectra.spectral.decomposition import leading_svd64

    matrix, bias, noise = _offset_matrix()
    item = record("kv_cache.K", 0, 0, matrix)
    result = offset_diagnostics(item, leading_svd64(matrix, 1), bias)

    sigma1 = float(torch.linalg.svdvals(matrix.double())[0])
    assert result["rows"] == 64
    assert result["sqrt_rows_mean_norm"] == pytest.approx(
        8 * float(torch.linalg.vector_norm(matrix.double().mean(dim=0)))
    )
    assert 0.99 < result["mean_to_sigma1"] <= 1 + 1e-12
    assert result["cos_u1_ones"] > 0.999 and result["cos_v1_mean"] > 0.999
    assert result["bias"]["sqrt_rows_norm"] / sigma1 == pytest.approx(result["bias"]["to_sigma1"])
    assert result["bias"]["cos_mean"] > 0.999
    assert result["bias"]["residual_mean_norm"] == pytest.approx(
        float(torch.linalg.vector_norm(noise.mean(dim=0))), rel=1e-4
    )

    rotated = MatrixRecord(
        target="kv_cache.K",
        layer=0,
        unit=0,
        matrix=matrix,
        axes={"rows": "tokens", "cols": "channels"},
        flags={"rope_applied": True, "hook_point": None},
    )
    post_rope = offset_diagnostics(rotated, leading_svd64(matrix, 1), bias)
    assert post_rope["bias"] is None and "RoPE" in post_rope["bias_reason"]


def test_mean_never_exceeds_the_leading_singular_value() -> None:
    from tensor_spectra.analysis.offset import offset_diagnostics
    from tensor_spectra.spectral.decomposition import leading_svd64

    generator = torch.Generator().manual_seed(4)
    for _ in range(20):
        matrix = torch.randn(30, 6, generator=generator) + torch.randn(6, generator=generator)
        result = offset_diagnostics(record("x", 0, 0, matrix), leading_svd64(matrix, 1), None)
        assert result["mean_to_sigma1"] <= 1 + 1e-9
        assert result["bias"] is None


def test_offset_run_reports_bias_centered_spectrum_and_sigma_ratios() -> None:
    config = load_config(CONFIG_PATH)
    config.targets.selected = ["kv_cache.K"]
    config.analysis.offset.enabled = True
    config.analysis.sigma_ratios = [2, 10]
    config.output.verbosity = "spectra"
    first, first_bias, _ = _offset_matrix(seed=1)
    second, second_bias, _ = _offset_matrix(seed=2)
    keys = TargetBundle(
        target="kv_cache.K",
        static=False,
        records=[record("kv_cache.K", 0, 0, first), record("kv_cache.K", 0, 1, second)],
        meta={
            "n_layers": 1,
            "n_units": 2,
            "R": 64,
            "C": 8,
            "runtime_dtype": "float32",
            "kernel_forced": False,
        },
        offsets={(0, 0): first_bias, (0, 1): second_bias},
    )
    units = run({"kv_cache.K": keys}, config)["targets"]["kv_cache.K"]["layers"][0]["units"]
    expected = torch.linalg.svdvals(first.double())
    assert units[0]["sigma_ratios"]["2"] == pytest.approx(float(expected[0] / expected[1]), 1e-5)
    assert units[0]["sigma_ratios"]["10"] is None  # only 8 singular values
    centered = first.double() - first.double().mean(dim=0)
    np.testing.assert_allclose(
        units[0]["centered_spectrum"]["singular_values"],
        torch.linalg.svdvals(centered).numpy(),
        rtol=1e-4,
    )
    assert units[1]["offset"]["bias"]["norm"] == pytest.approx(
        float(torch.linalg.vector_norm(second_bias)), rel=1e-6
    )

    config.analysis.compose = "layer"
    composed = run({"kv_cache.K": keys}, config)["targets"]["kv_cache.K"]
    whole = composed["layers"][0]["units"][0]["offset"]
    assert whole["bias"]["norm"] == pytest.approx(
        float(torch.linalg.vector_norm(torch.cat([first_bias, second_bias]))), rel=1e-6
    )
    assert "offset.bias.to_sigma1" in composed["model_summary"]


def test_centered_spectrum_has_no_spurious_value_when_the_offset_dominates() -> None:
    # Wide matrix (L <= C, as composed layers on short prompts) with a dominant offset:
    # centering in float32 left a spurious L-th singular value above the rank tolerance.
    from tensor_spectra.analysis.offset import _centered_spectra
    from tensor_spectra.spectral import SpectralOptions

    generator = torch.Generator().manual_seed(0)
    matrix = torch.randn(200, 1000, generator=generator) + 300 * torch.randn(
        1000, generator=generator
    )
    centered = _centered_spectra([record("x", 0, 0, matrix)], SpectralOptions(), "spectra")[0]
    assert centered["rank"]["algebraic"] == 199
    assert centered["rank_deficient"] is True
