import math

import numpy as np
import pytest
import torch

from tensor_spectra.spectral import (
    SpectralOptions,
    analyze_matrix,
    analyze_spectrum,
    analyze_truncated,
    randomized_singular_values,
    randomized_svd,
)


def matrix_with_spectrum(spectrum: list[float], rows: int, cols: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1234)
    left, _ = torch.linalg.qr(torch.randn(rows, min(rows, cols), generator=generator))
    right, _ = torch.linalg.qr(torch.randn(cols, min(rows, cols), generator=generator))
    diagonal = torch.diag(torch.tensor(spectrum, dtype=torch.float32))
    return left @ diagonal @ right.transpose(0, 1)


def test_known_spectrum_norms_and_ranks() -> None:
    expected = [4, 3, 2, 1, 0, 0]
    matrix = matrix_with_spectrum(expected, rows=8, cols=6)
    options = SpectralOptions(
        numerical_rank_tol_rel=(0.2,),
        energy_thresholds=(1.0,),
    )

    result = analyze_matrix(matrix, options)

    np.testing.assert_allclose(result["singular_values"], expected, atol=1e-6, rtol=0)
    assert result["norms"]["nuclear"] == pytest.approx(10, abs=1e-6)
    assert result["norms"]["frobenius"] == pytest.approx(math.sqrt(30), abs=1e-6)
    assert result["norms"]["spectral"] == pytest.approx(4, abs=1e-6)
    assert result["rank"]["stable"] == pytest.approx(30 / 16, abs=1e-6)
    assert result["rank"]["numerical"]["0.2"] == 4
    assert result["energy_rank"]["1"] == 4
    # Rank 4 of 6: sigma_min is float32 noise, flagged rather than read as an infinite kappa.
    assert result["rank_deficient"] is True
    assert result["condition_number"] > 1e5


@pytest.mark.parametrize("size", [1, 4, 10])
def test_identity_matrix_descriptors(size: int) -> None:
    result = analyze_matrix(
        torch.eye(size),
        SpectralOptions(energy_thresholds=(1.0,)),
    )

    np.testing.assert_allclose(result["singular_values"], np.ones(size), atol=1e-7)
    assert result["condition_number"] == pytest.approx(1)
    assert result["rank"]["stable"] == pytest.approx(size)
    assert result["rank"]["effective_entropy"] == pytest.approx(size, rel=1e-6)
    assert result["rank"]["effective_entropy_squared"] == pytest.approx(size, rel=1e-6)
    assert result["energy_rank"]["1"] == size


def test_rank_one_matrix_descriptors() -> None:
    left = torch.arange(1, 9, dtype=torch.float32).unsqueeze(1)
    right = torch.arange(1, 6, dtype=torch.float32).unsqueeze(0)
    result = analyze_matrix(
        left @ right,
        SpectralOptions(energy_thresholds=(0.99,)),
    )

    assert result["rank"]["algebraic"] == 1
    assert result["rank"]["stable"] == pytest.approx(1, abs=1e-6)
    assert result["rank"]["effective_entropy"] == pytest.approx(1, abs=1e-5)
    assert result["energy_rank"]["0.99"] == 1


@pytest.mark.parametrize("decay_type", ["power_law", "exponential"])
def test_decay_fit_recovers_known_coefficient(decay_type: str) -> None:
    indices = torch.arange(1, 65, dtype=torch.float32)
    coefficient = 1.7
    if decay_type == "power_law":
        spectrum = indices.pow(-coefficient)
        coefficient_name = "alpha"
    else:
        spectrum = torch.exp(-coefficient * indices)
        coefficient_name = "beta"
    result = analyze_matrix(
        torch.diag(spectrum),
        SpectralOptions(decay_type=decay_type),
    )

    assert result["decay"][coefficient_name] == pytest.approx(coefficient, rel=1e-4)
    assert result["decay"]["r2"] == pytest.approx(1, abs=1e-8)


@pytest.mark.parametrize("shape", [(100, 7), (7, 100), (13, 13)])
def test_random_matrix_matches_numpy_and_returns_thin_spectrum(shape: tuple[int, int]) -> None:
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=shape).astype(np.float32)
    result = analyze_matrix(matrix)
    expected_singular_values = np.linalg.svd(matrix, compute_uv=False)

    assert len(result["singular_values"]) == min(shape)
    np.testing.assert_allclose(
        result["singular_values"], expected_singular_values, rtol=2e-5, atol=1e-5
    )
    assert result["norms"]["frobenius"] == pytest.approx(np.linalg.norm(matrix, "fro"), rel=2e-6)
    assert result["norms"]["spectral"] == pytest.approx(np.linalg.norm(matrix, 2), rel=2e-5)
    assert result["norms"]["nuclear"] == pytest.approx(np.linalg.norm(matrix, "nuc"), rel=2e-5)


def test_truncated_spectrum_marks_partial_metrics_and_matches_partial_sums() -> None:
    result = analyze_spectrum(
        [4, 3, 2],
        matrix_shape=(8, 6),
        options=SpectralOptions(energy_thresholds=(1.0,)),
        truncated=True,
    )

    assert result["spectrum"] == "truncated@3"
    assert result["norms"]["nuclear"] == pytest.approx(9)
    assert result["norms"]["frobenius"] == pytest.approx(math.sqrt(29))
    assert result["norms"]["spectral"] == pytest.approx(4)
    assert result["rank"]["stable"] == pytest.approx(29 / 16)
    assert result["energy_rank"]["1"] == 3
    assert result["condition_number"] == pytest.approx(2)
    assert result["metric_status"]["norms.nuclear"] == "partial_lower_bound"
    assert result["metric_status"]["condition_number"] == "lower_bound"


def test_randomized_svd_recovers_leading_triplets_and_records_provenance() -> None:
    generator = torch.Generator().manual_seed(3)
    matrix = matrix_with_spectrum([9.0, 5.0, 3.0] + [1e-3] * 27, rows=40, cols=30)
    matrix = matrix + 1e-6 * torch.randn(matrix.shape, generator=generator)
    svd = randomized_svd(matrix, 3, seed=11, oversampling=4, compute_vectors=True)

    exact_left, exact_values, exact_right_h = torch.linalg.svd(matrix, full_matrices=False)
    torch.testing.assert_close(svd.values, exact_values[:3], rtol=1e-5, atol=1e-5)
    assert svd.left is not None and svd.right_h is not None
    assert svd.left.shape == (40, 3) and svd.right_h.shape == (3, 30)
    # Leading vectors match up to sign.
    for index in range(3):
        assert abs(float(svd.left[:, index] @ exact_left[:, index])) == pytest.approx(1, abs=1e-4)
        assert abs(float(svd.right_h[index] @ exact_right_h[index])) == pytest.approx(1, abs=1e-4)
    assert svd.provenance == {
        "method": "randomized",
        "top_k": 3,
        "oversampling": 4,
        "power_iterations": 2,
        "sketch_size": 7,
        "seed": 11,
    }
    # Values alone are unchanged by the vector computation.
    torch.testing.assert_close(
        randomized_singular_values(matrix, 3, seed=11, oversampling=4),
        svd.values,
        rtol=1e-5,
        atol=1e-6,
    )
    # A sketch spanning the smaller side falls back to the exact SVD.
    exact = randomized_svd(matrix, 3, seed=11, oversampling=40)
    assert exact.provenance["method"] == "exact"
    assert exact.provenance["sketch_size"] == 30
    torch.testing.assert_close(exact.values, exact_values[:3])


def test_analyze_truncated_adds_exact_structural_statistics_and_vectors() -> None:
    matrix = torch.randn((24, 10), generator=torch.Generator().manual_seed(5))
    options = SpectralOptions(
        compute_singular_vectors=True,
        top_k_vectors=2,
        per_row_value_stats=True,
        per_col_value_stats=True,
    )
    svd = randomized_svd(matrix, 4, seed=0, oversampling=2, compute_vectors=True)
    truncated = analyze_truncated(matrix, svd.values, options, left=svd.left, right_h=svd.right_h)
    full = analyze_matrix(matrix, options)

    assert truncated["spectrum"] == "truncated@4"
    assert "metric_status" in truncated
    assert truncated["row_norm_stats"] == pytest.approx(full["row_norm_stats"])
    assert truncated["col_norm_stats"] == pytest.approx(full["col_norm_stats"])
    for key in ("column_stats", "row_value_stats", "col_value_stats"):
        for name, value in full[key].items():
            torch.testing.assert_close(truncated[key][name], value)
    assert truncated["coherence"]["k"] == 2
    assert truncated["singular_vectors"]["left"].shape == (24, 2)
    assert truncated["singular_vectors"]["right"].shape == (10, 2)

    without_vectors = analyze_truncated(matrix, svd.values, options)
    assert without_vectors["coherence"] is None
    assert without_vectors["singular_vectors"] is None
    assert without_vectors["row_norm_stats"] == pytest.approx(full["row_norm_stats"])

    broken = matrix.clone()
    broken[0, 0] = math.nan
    invalid = analyze_truncated(broken, svd.values, options)
    assert invalid["valid"] is False
    assert invalid["issues"] == ["non_finite_input"]


def test_zero_and_non_finite_inputs_are_flagged_without_crashing() -> None:
    zero = analyze_matrix(torch.zeros((4, 3)))
    assert zero["valid"]
    assert zero["issues"] == ["zero_matrix"]
    assert zero["rank"]["stable"] == 0
    assert zero["rank"]["effective_entropy"] == 0
    assert zero["energy_rank"] == {"0.9": 0, "0.95": 0, "0.99": 0}
    assert math.isinf(zero["condition_number"])

    for value in (float("nan"), float("inf"), float("-inf")):
        matrix = torch.zeros((3, 2))
        matrix[0, 0] = value
        invalid = analyze_matrix(matrix)
        assert not invalid["valid"]
        assert invalid["issues"] == ["non_finite_input"]
        assert invalid["norms"] is None


def test_structural_statistics_and_optional_coherence() -> None:
    matrix = torch.ones((8, 1)) @ torch.tensor([[1.0, 2.0, 3.0, 20.0]])
    result = analyze_matrix(
        matrix,
        SpectralOptions(compute_singular_vectors=True, top_k_vectors=1),
    )

    assert set(result["row_norm_stats"]) == {"max", "mean", "p50", "p99"}
    assert result["col_norm_stats"]["outlier_count"] == 1
    assert result["column_stats"]["dynamic_range"].tolist() == [0, 0, 0, 0]
    assert result["column_stats"]["excess_kurtosis"].tolist() == [0, 0, 0, 0]
    assert result["coherence"]["value"] == pytest.approx(1, abs=1e-6)
    assert result["coherence"]["k"] == 1
    assert result["singular_vectors"]["left"].shape == (8, 1)
    assert result["singular_vectors"]["right"].shape == (4, 1)


def test_optional_row_and_column_value_statistics_are_vectorized() -> None:
    matrix = torch.tensor(
        [
            [1.0, -2.0, 0.0],
            [4.0, 5.0, -6.0],
            [-1.0, 2.0, 3.0],
        ]
    )

    disabled = analyze_matrix(matrix)
    assert disabled["row_value_stats"] is None
    assert disabled["col_value_stats"] is None

    result = analyze_matrix(
        matrix,
        SpectralOptions(per_row_value_stats=True, per_col_value_stats=True),
    )
    row_stats = result["row_value_stats"]
    col_stats = result["col_value_stats"]

    assert set(row_stats) == {
        "min",
        "max",
        "positive_count",
        "negative_count",
        "zero_count",
        "mean",
        "median",
        "variance",
        "std",
        "q25",
        "q75",
    }
    torch.testing.assert_close(row_stats["min"], torch.tensor([-2.0, -6.0, -1.0]))
    torch.testing.assert_close(row_stats["max"], torch.tensor([1.0, 5.0, 3.0]))
    torch.testing.assert_close(row_stats["positive_count"], torch.tensor([1, 2, 2]))
    torch.testing.assert_close(row_stats["negative_count"], torch.tensor([1, 1, 1]))
    torch.testing.assert_close(row_stats["zero_count"], torch.tensor([1, 0, 0]))
    torch.testing.assert_close(row_stats["mean"], matrix.mean(dim=1))
    torch.testing.assert_close(row_stats["median"], matrix.median(dim=1).values)
    torch.testing.assert_close(row_stats["variance"], matrix.var(dim=1, unbiased=False))
    torch.testing.assert_close(row_stats["std"], matrix.std(dim=1, unbiased=False))
    torch.testing.assert_close(row_stats["q25"], torch.quantile(matrix, 0.25, dim=1))
    torch.testing.assert_close(row_stats["q75"], torch.quantile(matrix, 0.75, dim=1))

    torch.testing.assert_close(col_stats["min"], torch.tensor([-1.0, -2.0, -6.0]))
    torch.testing.assert_close(col_stats["max"], torch.tensor([4.0, 5.0, 3.0]))
    torch.testing.assert_close(col_stats["positive_count"], torch.tensor([2, 2, 1]))
    torch.testing.assert_close(col_stats["negative_count"], torch.tensor([1, 1, 1]))
    torch.testing.assert_close(col_stats["zero_count"], torch.tensor([0, 0, 1]))
    torch.testing.assert_close(col_stats["mean"], matrix.mean(dim=0))


def test_full_svd_vectors_are_economy_sized_and_top_k_gated() -> None:
    matrix = torch.randn((40, 6), generator=torch.Generator().manual_seed(9))
    result = analyze_matrix(
        matrix,
        SpectralOptions(compute_singular_vectors=True, top_k_vectors=3),
    )

    assert result["singular_vectors"]["left"].shape == (40, 3)
    assert result["singular_vectors"]["right"].shape == (6, 3)


def test_spectrum_validation_rejects_unsorted_or_incomplete_full_input() -> None:
    with pytest.raises(ValueError, match="non-increasing"):
        analyze_spectrum([3, 4], (4, 4))
    with pytest.raises(ValueError, match="full spectrum"):
        analyze_spectrum([4, 3], (4, 4), truncated=False)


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
    ],
)
def test_batched_analysis_matches_single_matrix_results(options: SpectralOptions) -> None:
    import math

    import numpy as np

    from tensor_spectra.spectral import analyze_matrices

    generator = torch.Generator().manual_seed(3)
    matrices = [
        torch.randn(12, 5, generator=generator),
        torch.randn(7, 9, generator=generator),
        torch.zeros(12, 5),
        torch.full((12, 5), float("nan")),
        torch.randn(12, 5, generator=generator),
    ]
    batched = analyze_matrices(matrices, options)
    assert len(batched) == len(matrices)

    def same(left, right, path="$"):
        if isinstance(left, dict):
            assert left.keys() == right.keys(), path
            for key in left:
                same(left[key], right[key], f"{path}.{key}")
        elif isinstance(left, (list, tuple)):
            assert len(left) == len(right), path
            for index, (first, second) in enumerate(zip(left, right, strict=True)):
                same(first, second, f"{path}[{index}]")
        elif isinstance(left, torch.Tensor):
            assert torch.allclose(left, right, rtol=1e-5, atol=1e-6, equal_nan=True), path
        elif isinstance(left, float) and not isinstance(left, bool):
            assert (math.isnan(left) and math.isnan(right)) or np.isclose(
                left, right, rtol=1e-5, atol=1e-6
            ), (path, left, right)
        else:
            assert left == right, (path, left, right)

    for matrix, result in zip(matrices, batched, strict=True):
        single = analyze_matrix(matrix, options)
        if options.compute_singular_vectors and result["singular_vectors"] is not None:
            # Singular vectors are defined up to sign; compare projectors instead.
            for side in ("left", "right"):
                a, b = result["singular_vectors"][side], single["singular_vectors"][side]
                assert torch.allclose(a @ a.T, b @ b.T, atol=1e-5)
            result = {**result, "singular_vectors": None}
            single = {**single, "singular_vectors": None}
        same(result, single)
    assert batched[2]["issues"] == ["zero_matrix"]
    assert batched[3]["valid"] is False


# Leading decompositions through the Gram matrix ---------------------------------------------


def _decaying(rows: int, cols: int, seed: int = 3) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    scales = torch.arange(1, cols + 1, dtype=torch.float64) ** -0.8
    return torch.randn(rows, cols, generator=generator, dtype=torch.float64) * scales + 0.05


@pytest.mark.parametrize("shape", [(160, 400), (400, 160), (200, 200)])
def test_gram_decomposition_matches_an_exact_svd(shape: tuple[int, int]) -> None:
    from tensor_spectra.spectral.decomposition import GRAM_MIN_SIDE, canonical_signs, leading_svd64

    assert min(shape) >= GRAM_MIN_SIDE
    matrix = _decaying(*shape)
    rank = 24
    left, singular_values, right_h = leading_svd64(matrix.float(), rank)
    exact_left, exact_values, exact_right_h = canonical_signs(
        torch.linalg.svd(matrix.float().double(), full_matrices=False)
    )

    assert left.shape == (shape[0], rank) and right_h.shape == (rank, shape[1])
    assert singular_values.shape == exact_values.shape
    torch.testing.assert_close(singular_values, exact_values, rtol=0, atol=1e-12 * exact_values[0])
    # Same canonical signs, so the vectors themselves agree.
    torch.testing.assert_close(left, exact_left[:, :rank], rtol=0, atol=1e-9)
    torch.testing.assert_close(right_h, exact_right_h[:rank], rtol=0, atol=1e-9)
    torch.testing.assert_close(
        left.T @ left, torch.eye(rank, dtype=torch.float64), atol=1e-10, rtol=0
    )


def test_rank_deficient_leading_vectors_fall_back_to_an_exact_svd() -> None:
    from tensor_spectra.spectral.decomposition import leading_svd64

    generator = torch.Generator().manual_seed(5)
    low_rank = torch.randn(150, 4, generator=generator) @ torch.randn(4, 300, generator=generator)
    left, singular_values, right_h = leading_svd64(low_rank, 8)

    assert bool(torch.isfinite(left).all() and torch.isfinite(right_h).all())
    torch.testing.assert_close(left.T @ left, torch.eye(8, dtype=torch.float64), atol=1e-10, rtol=0)
    reconstruction = (left[:, :4] * singular_values[:4]) @ right_h[:4]
    torch.testing.assert_close(reconstruction, low_rank.double(), atol=1e-4, rtol=0)


def test_decomposition_cache_computes_each_matrix_once_at_the_planned_rank(monkeypatch) -> None:
    from tensor_spectra.spectral import decomposition

    calls: list[int] = []
    original = decomposition.leading_svd64

    def counting(matrix: torch.Tensor, rank: int):
        calls.append(rank)
        return original(matrix, rank)

    monkeypatch.setattr(decomposition, "leading_svd64", counting)
    cache = decomposition.DecompositionCache(lambda shape: 12)
    matrix = _decaying(40, 60).float()

    first = cache.get(matrix, 4)
    assert first[0].shape[1] == 12
    assert cache.get(matrix, 12) is first
    assert calls == [12]
    cache.get(matrix, 20)  # more vectors than planned: recomputed once
    assert calls == [12, 20]
    cache.discard(matrix)
    cache.get(matrix, 0)
    assert calls == [12, 20, 12]


def test_shared_float64_decompositions_replace_the_fp32_svd() -> None:
    from tensor_spectra.spectral import analyze_matrices
    from tensor_spectra.spectral.decomposition import leading_svd64

    generator = torch.Generator().manual_seed(5)
    scales = torch.arange(1, 301, dtype=torch.float32) ** -0.7
    matrices = [torch.randn(200, 300, generator=generator) * scales for _ in range(2)]
    options = SpectralOptions(compute_singular_vectors=True, top_k_vectors=8)

    fp32 = analyze_matrices(matrices, options)
    shared = analyze_matrices(
        matrices, options, [leading_svd64(matrices[0], 8), leading_svd64(matrices[1], 8)]
    )

    for expected, actual in zip(fp32, shared, strict=True):
        assert expected["analysis_dtype"] == "float32"
        assert actual["analysis_dtype"] == "float64"
        np.testing.assert_allclose(
            actual["singular_values"], expected["singular_values"], rtol=1e-4, atol=1e-6
        )
        assert actual["rank"]["algebraic"] == expected["rank"]["algebraic"]
        assert actual["energy_rank"] == expected["energy_rank"]
        assert actual["norms"]["spectral"] == pytest.approx(expected["norms"]["spectral"], 1e-5)
        assert actual["coherence"] == pytest.approx(expected["coherence"], rel=1e-4)
        for side in ("left", "right"):
            ours = actual["singular_vectors"][side]
            theirs = expected["singular_vectors"][side]
            assert ours.shape == theirs.shape == (200 if side == "left" else 300, 8)
            # Vectors are defined up to a joint sign flip per pair.
            np.testing.assert_allclose(
                (ours * theirs).sum(dim=0).abs(), torch.ones(8), rtol=0, atol=1e-4
            )
        assert actual["col_norm_stats"] == expected["col_norm_stats"]


def test_shared_decompositions_must_match_the_matrices() -> None:
    from tensor_spectra.spectral import analyze_matrices
    from tensor_spectra.spectral.engine import SpectralInputError

    with pytest.raises(SpectralInputError, match="one entry"):
        analyze_matrices([torch.eye(3), torch.eye(3)], decompositions=[None])
