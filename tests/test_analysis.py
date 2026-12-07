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
