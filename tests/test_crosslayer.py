from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tensor_spectra.analysis import (
    CrossLayerError,
    adjusted_rand_index,
    analyze_cross_layer,
    cluster_similarity,
    clustering_metric,
    compare_matrices,
    cross_target_agreement,
    linear_cka,
    run,
    similarity_matrix,
)
from tensor_spectra.config import ConfigError, load_config
from tensor_spectra.extraction import MatrixRecord, TargetBundle

CONFIG_PATH = Path(__file__).parent / "configs" / "tiny.yaml"


def _record(
    target: str,
    layer: int,
    matrix: torch.Tensor,
    *,
    unit: int | None = None,
    static: bool = False,
) -> MatrixRecord:
    return MatrixRecord(
        target=target,
        layer=layer,
        unit=unit,
        matrix=matrix.float(),
        axes=(
            {"rows": "out_dim", "cols": "in_dim"}
            if static
            else {"rows": "tokens", "cols": "channels"}
        ),  # type: ignore[arg-type]
        flags={"rope_applied": None, "hook_point": None},
    )


def _bundle(
    matrices: list[torch.Tensor] | list[list[torch.Tensor]],
    *,
    target: str = "hidden_states",
    static: bool = False,
) -> TargetBundle:
    nested = matrices if isinstance(matrices[0], list) else [[matrix] for matrix in matrices]
    records = [
        _record(
            target,
            layer,
            matrix,
            unit=unit if len(layer_matrices) > 1 else None,
            static=static,
        )
        for layer, layer_matrices in enumerate(nested)
        for unit, matrix in enumerate(layer_matrices)
    ]
    first = records[0].matrix
    return TargetBundle(
        target=target,
        static=static,
        records=records,
        meta={
            "n_layers": len(nested),
            "n_units": max(len(layer) for layer in nested),
            "R": first.shape[0],
            "C": first.shape[1],
            "runtime_dtype": "float32",
            "kernel_forced": False,
        },
    )


def test_linear_cka_invariances_and_independent_limit() -> None:
    generator = torch.Generator().manual_seed(5)
    matrix = torch.randn((1000, 8), generator=generator)
    rotation = torch.linalg.qr(torch.randn((8, 8), generator=generator)).Q
    independent = torch.randn((1000, 8), generator=generator)

    assert linear_cka(matrix, matrix) == pytest.approx(1.0, abs=1e-12)
    assert linear_cka(matrix, matrix @ rotation) == pytest.approx(1.0, abs=1e-12)
    assert linear_cka(matrix, 7.0 * matrix) == pytest.approx(1.0, abs=1e-12)
    assert linear_cka(matrix, independent) < 0.05


def test_principal_angle_identical_and_orthogonal_limits() -> None:
    identity = torch.eye(4)
    identical = compare_matrices(identity[:, :2], identity[:, :2], "principal_angles", top_k=2)
    orthogonal = compare_matrices(identity[:, :2], identity[:, 2:], "principal_angles", top_k=2)

    assert identical.similarity == pytest.approx(1.0, abs=1e-7)
    assert identical.distance == pytest.approx(0.0, abs=1e-7)
    assert identical.details["chordal_distance"] == pytest.approx(0.0, abs=1e-7)
    assert orthogonal.similarity == pytest.approx(0.0, abs=1e-7)
    assert orthogonal.details["mean_angle"] == pytest.approx(np.pi / 2, abs=1e-7)


def test_similarity_matrix_is_symmetric_and_adjacent_curve_is_superdiagonal() -> None:
    generator = torch.Generator().manual_seed(9)
    bundle = _bundle([torch.randn((64, 4), generator=generator) for _ in range(4)])
    result = similarity_matrix(bundle, "cka")
    matrix = np.asarray(result["matrix"])

    np.testing.assert_allclose(matrix, matrix.T, atol=0, rtol=0)
    np.testing.assert_allclose(np.diag(matrix), np.ones(4), atol=0, rtol=0)
    np.testing.assert_allclose(result["adjacent_curve"], np.diag(matrix, k=1))


def test_agglomerative_clustering_recovers_blocks_and_collapses_identical() -> None:
    similarity = np.asarray(
        [
            [1.00, 0.99, 0.98, 0.05, 0.04, 0.03],
            [0.99, 1.00, 0.99, 0.04, 0.05, 0.04],
            [0.98, 0.99, 1.00, 0.03, 0.04, 0.05],
            [0.05, 0.04, 0.03, 1.00, 0.99, 0.98],
            [0.04, 0.05, 0.04, 0.99, 1.00, 0.99],
            [0.03, 0.04, 0.05, 0.98, 0.99, 1.00],
        ]
    )
    clustered = cluster_similarity(similarity)
    assert clustered["n_clusters"] == 2
    assert clustered["labels"] == [0, 0, 0, 1, 1, 1]
    assert clustered["silhouette"] > 0.9
    assert len(clustered["linkage"]) == 5

    identical = cluster_similarity(np.ones((5, 5)))
    assert identical["n_clusters"] == 1
    assert identical["labels"] == [0, 0, 0, 0, 0]


def test_static_dispatch_rejects_cka_and_runs_geometry_measures() -> None:
    first = torch.randn((6, 4), generator=torch.Generator().manual_seed(1))
    second = torch.randn((6, 4), generator=torch.Generator().manual_seed(2))
    with pytest.raises(CrossLayerError, match="undefined for static"):
        compare_matrices(first, second, "cka", static=True)

    principal = compare_matrices(first, second, "principal_angles", static=True, top_k=2)
    spectral = compare_matrices(first, second, "spectral_divergence", static=True)
    assert 0 <= principal.similarity <= 1
    assert principal.details["subspace_side"] == "input"
    assert 0 <= spectral.similarity <= 1

    config = load_config(CONFIG_PATH)
    weights = _bundle([first, second], target="weights.q_proj", static=True)
    analyzed = analyze_cross_layer(weights, config)
    assert analyzed["measures"]["cka"]["enabled"] is False
    assert "matrix" in analyzed["measures"]["principal_angles"]
    assert "matrix" in analyzed["measures"]["spectral_divergence"]
    # Clustering falls back to the static-compatible measure instead of being disabled.
    assert config.cross_layer.clustering.metric == "cka"
    assert analyzed["clustering"]["enabled"] is True
    assert analyzed["clustering"]["measure"] == "principal_angles"
    assert len(analyzed["clustering"]["labels"]) == 2


def test_static_clustering_metric_is_configurable_and_rejects_cka() -> None:
    generator = torch.Generator().manual_seed(5)
    weights = _bundle(
        [torch.randn((6, 4), generator=generator) for _ in range(4)],
        target="weights.q_proj",
        static=True,
    )
    config = load_config(
        CONFIG_PATH,
        overrides=[
            "--cross_layer.measures",
            "[cka]",
            "--cross_layer.clustering.static_metric",
            "spectral_divergence",
        ],
    )
    analyzed = analyze_cross_layer(weights, config)
    # Computed on demand when the measure is not among cross_layer.measures.
    assert "spectral_divergence" not in analyzed["measures"]
    assert analyzed["clustering"]["enabled"] is True
    assert analyzed["clustering"]["measure"] == "spectral_divergence"
    assert clustering_metric(config, static=False) == "cka"

    with pytest.raises(ConfigError, match="static_metric"):
        load_config(CONFIG_PATH, overrides=["--cross_layer.clustering.static_metric", "cka"])


def test_per_unit_hungarian_matching_handles_swapped_units() -> None:
    generator = torch.Generator().manual_seed(17)
    first = torch.randn((256, 3), generator=generator)
    second = torch.randn((256, 3), generator=generator)
    bundle = _bundle([[first, second], [second, first]], target="kv_cache.K")

    identity = similarity_matrix(
        bundle, "cka", granularity="per_unit", per_unit_matching="identity"
    )
    matched = similarity_matrix(
        bundle, "cka", granularity="per_unit", per_unit_matching="hungarian"
    )
    assert identity["matrix"][0][1] < 0.1
    assert matched["matrix"][0][1] == pytest.approx(1.0, abs=1e-12)
    pairs = matched["pair_details"][0]["pairs"]
    assert [(pair["left_unit"], pair["right_unit"]) for pair in pairs] == [(0, 1), (1, 0)]


def test_cross_target_ari_and_orchestrator_integration() -> None:
    identical = adjusted_rand_index([0, 0, 1, 1], [7, 7, 3, 3])
    assert identical == pytest.approx(1.0)
    rng = np.random.default_rng(21)
    independent = adjusted_rand_index(
        rng.integers(0, 4, size=1000).tolist(),
        rng.integers(0, 4, size=1000).tolist(),
    )
    assert abs(independent) < 0.05

    target_results = {
        "a": {
            "inter_layer_similarity": {
                "layers": [0, 1, 2, 3],
                "clustering": {"labels": [0, 0, 1, 1]},
            }
        },
        "b": {
            "inter_layer_similarity": {
                "layers": [0, 1, 2, 3],
                "clustering": {"labels": [4, 4, 2, 2]},
            }
        },
    }
    agreement = cross_target_agreement(target_results)
    assert agreement["cluster_label_agreement"]["a|b"]["adjusted_rand_index"] == 1

    generator = torch.Generator().manual_seed(31)
    matrices = [torch.randn((128, 4), generator=generator) for _ in range(4)]
    config = load_config(CONFIG_PATH)
    first_run = run([_bundle(matrices)], config)
    second_run = run([_bundle(matrices)], config)
    first_result = first_run["targets"]["hidden_states"]["inter_layer_similarity"]
    second_result = second_run["targets"]["hidden_states"]["inter_layer_similarity"]
    assert first_result == second_result
    assert first_result["enabled"] is True
    assert first_result["clustering"]["labels"] == second_result["clustering"]["labels"]


@pytest.mark.parametrize("dim", [0, 1])
def test_layer_concatenation_is_never_kept_alive(dim: int) -> None:
    from tensor_spectra.analysis.crosslayer.features import MatrixFeatures
    from tensor_spectra.analysis.crosslayer.measures import compare_matrices

    generator = torch.Generator().manual_seed(4)
    shape = (5, 7) if dim == 1 else (7, 5)

    def parts() -> list[torch.Tensor]:
        return [torch.randn(shape, generator=generator) for _ in range(3)]

    left, right = parts(), parts()
    lazy = [MatrixFeatures.concatenated(left, dim), MatrixFeatures.concatenated(right, dim)]
    eager = [MatrixFeatures(torch.cat(left, dim)), MatrixFeatures(torch.cat(right, dim))]
    assert lazy[0].shape == eager[0].shape
    torch.testing.assert_close(lazy[0].matrix, eager[0].matrix, rtol=0, atol=0)
    torch.testing.assert_close(lazy[0].as_float64(), eager[0].as_float64(), rtol=0, atol=0)
    for measure in ("cka", "principal_angles", "spectral_divergence", "procrustes", "raw"):
        expected = compare_matrices(*eager, measure, top_k=3)
        actual = compare_matrices(*lazy, measure, top_k=3)
        assert actual.similarity == pytest.approx(expected.similarity, rel=1e-12, abs=1e-12)
        assert actual.distance == pytest.approx(expected.distance, rel=1e-12, abs=1e-12)
    # Only references to the unit matrices are held: no concatenated copy stays cached.
    assert all(features._matrix is None for features in lazy)
    assert all(a is b for a, b in zip(lazy[0]._parts, left, strict=True))
