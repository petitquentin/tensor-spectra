from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import pytest
import torch

from tensor_spectra.analysis import run
from tensor_spectra.approx import (
    canonical_signs,
    combined_pareto,
    low_rank_curve,
    quantization_curve,
    shared_operating_points,
    truncated_svd,
)
from tensor_spectra.config import load_config
from tensor_spectra.extraction import MatrixRecord, TargetBundle
from tensor_spectra.testing import synthetic_bundles

CONFIG_PATH = Path(__file__).parent / "configs" / "tiny.yaml"


def _known_spectrum() -> torch.Tensor:
    generator = torch.Generator().manual_seed(41)
    left = torch.linalg.qr(torch.randn((12, 5), generator=generator)).Q
    right = torch.linalg.qr(torch.randn((5, 5), generator=generator)).Q
    singular_values = torch.tensor([8.0, 4.0, 2.0, 1.0, 0.5])
    return (left * singular_values) @ right.T


def test_low_rank_errors_match_spectral_identities_and_are_monotonic() -> None:
    matrix = _known_spectrum()
    singular_values = torch.linalg.svdvals(matrix.double())
    curve = low_rank_curve(matrix, [1, 2, 3, 4, 5])

    for index, rank in enumerate(curve["ranks"]):
        expected_frobenius = math.sqrt(
            float(singular_values[rank:].square().sum() / singular_values.square().sum())
        )
        expected_spectral = (
            float(singular_values[rank] / singular_values[0])
            if rank < len(singular_values)
            else 0.0
        )
        assert curve["frobenius_error"][index] == pytest.approx(expected_frobenius, abs=1e-10)
        assert curve["spectral_error"][index] == pytest.approx(expected_spectral, abs=1e-10)
        assert curve["frobenius_error"][index] == pytest.approx(
            math.sqrt(max(0.0, 1 - curve["energy_retained"][index])), abs=1e-10
        )
    assert curve["frobenius_error"] == sorted(curve["frobenius_error"], reverse=True)
    assert curve["spectral_error"] == sorted(curve["spectral_error"], reverse=True)
    assert curve["frobenius_error"][-1] == 0
    assert curve["spectral_error"][-1] == 0


def test_truncated_svd_beats_random_rank_projection() -> None:
    matrix = _known_spectrum().double()
    optimal = truncated_svd(matrix, 2)
    generator = torch.Generator().manual_seed(3)
    random_basis = torch.linalg.qr(
        torch.randn((matrix.shape[1], 2), generator=generator, dtype=torch.float64)
    ).Q
    random_reconstruction = matrix @ random_basis @ random_basis.T
    assert torch.linalg.matrix_norm(matrix - optimal) <= torch.linalg.matrix_norm(
        matrix - random_reconstruction
    )


def test_uniform_quantization_matches_mse_anchor_and_sqnr_scaling() -> None:
    matrix = torch.linspace(-1, 1, 200_000).reshape(400, 500)
    curve = quantization_curve(matrix, [4, 5, 6, 7, 8], granularity="per_tensor")
    for bits, mse in zip(curve["bits"], curve["mse"], strict=True):
        step = 2 / (2**bits - 1)
        assert mse == pytest.approx(step**2 / 12, rel=0.03)
    assert curve["frobenius_error"] == sorted(curve["frobenius_error"], reverse=True)
    improvements = [
        second - first
        for first, second in zip(curve["sqnr_db"][:-1], curve["sqnr_db"][1:], strict=True)
    ]
    assert sum(improvements) / len(improvements) == pytest.approx(6.0, abs=0.3)


def test_quantization_granularity_handles_axis_specific_outliers() -> None:
    generator = torch.Generator().manual_seed(8)
    column_outliers = torch.randn((256, 16), generator=generator)
    column_outliers[:, 0] *= 100
    tensor_error = quantization_curve(column_outliers, [4], granularity="per_tensor")[
        "frobenius_error"
    ][0]
    column_error = quantization_curve(column_outliers, [4], granularity="per_col")[
        "frobenius_error"
    ][0]
    assert column_error < tensor_error

    row_outliers = torch.randn((16, 256), generator=generator)
    row_outliers[0, :] *= 100
    tensor_error = quantization_curve(row_outliers, [4], granularity="per_tensor")[
        "frobenius_error"
    ][0]
    row_error = quantization_curve(row_outliers, [4], granularity="per_row")["frobenius_error"][0]
    assert row_error < tensor_error


def test_combined_memory_accounting_and_budget_monotonicity() -> None:
    generator = torch.Generator().manual_seed(23)
    matrix = torch.randn((16, 8), generator=generator)
    result = combined_pareto(
        matrix,
        [1, 2, 4, 8],
        [2, 4, 8],
        [2.0, 4.0, 8.0],
        scheme="affine",
        granularity="per_tensor",
    )
    for point in result["surface"]:
        expected_factor_bits = (16 + 8) * point["rank"] * point["bits"]
        assert point["factor_bits"] == expected_factor_bits
        assert point["scale_zero_point_bits"] == 2 * 64
        assert point["total_bits"] == expected_factor_bits + 2 * 64
        assert point["total_bytes"] == math.ceil(point["total_bits"] / 8)
    errors = [value for value in result["best_error"] if value is not None]
    assert errors == sorted(errors, reverse=True)


def test_shared_operating_points_choose_one_configuration_on_the_mean_surface() -> None:
    generator = torch.Generator().manual_seed(41)
    matrices = [torch.randn((24, 12), generator=generator) for _ in range(3)]
    matrices[0][:, 0] *= 30  # a column outlier makes this matrix prefer other choices
    budgets = [1.0, 2.0, 4.0, 8.0]
    results = [combined_pareto(matrix, [1, 2, 4, 8], [2, 4, 8], budgets) for matrix in matrices]
    shared = shared_operating_points(results, budgets)

    assert shared["matrix_count"] == 3
    assert len(shared["surface"]) == len(results[0]["surface"])
    for point in shared["surface"]:
        members = [
            next(
                item
                for item in result["surface"]
                if (item["rank"], item["bits"]) == (point["rank"], point["bits"])
            )
            for result in results
        ]
        assert point["frobenius_error"] == pytest.approx(
            sum(item["frobenius_error"] for item in members) / 3
        )
        assert point["total_bits"] == sum(item["total_bits"] for item in members)
        assert point["bits_per_value"] == pytest.approx(point["total_bits"] / (3 * 24 * 12))
    for index, selection in enumerate(shared["budget_selection"]):
        feasible = [
            point
            for point in shared["surface"]
            if point["bits_per_value"] <= selection["budget_bits_per_value"]
        ]
        if not feasible:
            assert selection["best_error"] is None
            continue
        best = min(feasible, key=lambda point: point["frobenius_error"])
        # The chosen configuration is the one whose mean error is reported.
        assert (selection["chosen_rank"], selection["chosen_bits"]) == (best["rank"], best["bits"])
        assert selection["best_error"] == best["frobenius_error"]
        # One shared configuration cannot beat each matrix at its own best point.
        per_matrix = [result["best_error"][index] for result in results]
        assert selection["best_error"] >= sum(per_matrix) / 3 - 1e-12
    errors = [value for value in shared["best_error"] if value is not None]
    assert errors == sorted(errors, reverse=True)


def test_shared_operating_points_keep_unpaired_widths_and_common_configurations() -> None:
    from tensor_spectra.approx.combined import FactorQuantization

    generator = torch.Generator().manual_seed(43)
    left = FactorQuantization((4, 8))
    right = FactorQuantization((2, 4))
    unpaired = [
        combined_pareto(
            torch.randn((16, 8), generator=generator), [1, 2], [4], [64.0], left=left, right=right
        )
        for _ in range(2)
    ]
    shared = shared_operating_points(unpaired, [64.0])
    assert len(shared["surface"]) == 2 * 2 * 2
    assert {"left_bits", "right_bits"} <= shared["surface"][0].keys()
    assert shared["chosen_left_bits"][0] is not None

    # Fractional ranks resolve differently per shape: only shared configurations remain.
    mixed = [
        combined_pareto(torch.randn(shape, generator=generator), [0.5], [4], [64.0])
        for shape in ((16, 8), (16, 4))
    ]
    assert {point["rank"] for point in mixed[0]["surface"]} != {
        point["rank"] for point in mixed[1]["surface"]
    }
    empty = shared_operating_points(mixed, [64.0])
    assert empty["surface"] == []
    assert empty["best_error"] == [None]


def test_combined_errors_do_not_depend_on_lapack_singular_vector_signs() -> None:
    # LAPACK builds return singular pairs with arbitrary joint signs; quantizing the factors
    # is sign-sensitive, so the decomposition is canonicalized before quantization.
    generator = torch.Generator().manual_seed(29)
    matrix = torch.randn((24, 32), generator=generator, dtype=torch.float64)
    left, singular_values, right_h = torch.linalg.svd(matrix, full_matrices=False)
    flips = torch.ones_like(singular_values)
    flips[1::2] = -1
    options = {"scheme": "affine", "granularity": "per_col"}
    reference = combined_pareto(matrix, [2, 4, 8], [2, 3, 4], [1.0, 2.0, 4.0], **options)
    flipped = combined_pareto(
        matrix,
        [2, 4, 8],
        [2, 3, 4],
        [1.0, 2.0, 4.0],
        decomposition=canonical_signs((left * flips, singular_values, right_h * flips[:, None])),
        **options,
    )
    assert flipped["surface"] == reference["surface"]


def test_approximation_orchestration_is_target_agnostic_and_gated() -> None:
    matrix = _known_spectrum().float()
    record = MatrixRecord(
        target="weights.q_proj",
        layer=0,
        unit=None,
        matrix=matrix,
        axes={"rows": "out_dim", "cols": "in_dim"},
        flags={"rope_applied": None, "hook_point": "state_dict.q_proj.weight"},
    )
    bundle = TargetBundle(
        target="weights.q_proj",
        static=True,
        records=[record],
        meta={
            "n_layers": 1,
            "n_units": 1,
            "R": matrix.shape[0],
            "C": matrix.shape[1],
            "runtime_dtype": "float32",
            "kernel_forced": False,
        },
    )
    config = load_config(CONFIG_PATH)
    config.cross_layer.enabled = False
    result = run([bundle], config)["targets"]["weights.q_proj"]["approximation"]
    assert result["enabled"] is True
    assert result["records"][0]["axes"] == {"rows": "out_dim", "cols": "in_dim"}
    assert result["low_rank"]["ranks"][-1] == min(matrix.shape)
    assert result["quantization"]["bits"] == sorted(config.approximation.quantization.bits)

    config.approximation.enabled = False
    disabled = run([bundle], config)["targets"]["weights.q_proj"]["approximation"]
    assert disabled["enabled"] is False


@pytest.mark.parametrize("granularity", ["per_tensor", "per_row", "per_col", "per_group"])
@pytest.mark.parametrize("scheme", ["affine", "symmetric"])
@pytest.mark.parametrize("clip_percentile", [None, 99.0])
def test_multi_width_quantization_equals_single_width(granularity, scheme, clip_percentile):
    from tensor_spectra.approx.low_rank import _matrix
    from tensor_spectra.approx.quant import _quantize_dequantize_many, quantize_dequantize

    matrix = torch.randn(13, 7, generator=torch.Generator().manual_seed(1))
    options = {
        "scheme": scheme,
        "granularity": granularity,
        "group_size": 5,
        "clip_percentile": clip_percentile,
    }
    widths = [2, 3, 4, 8, 32]
    many = _quantize_dequantize_many(_matrix(matrix), widths, **options)
    for width, quantized in zip(widths, many, strict=True):
        single = quantize_dequantize(matrix, width, **options)
        assert torch.equal(quantized.value, single.value)
        assert quantized.scale_count == single.scale_count


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple MPS device")
def test_full_analysis_runs_on_mps_captures() -> None:
    # MPS has no float64: every float64 analysis path must move to the CPU first.
    config = load_config(CONFIG_PATH)
    targets = ("queries.Q", "kv_cache.K", "kv_cache.V")
    config.targets.selected = list(targets)
    config.approximation.attention_aware.enabled = True
    config.approximation.low_rank.whiten = True
    on_cpu = synthetic_bundles("golden", targets=targets, seed=config.seed)
    on_mps = {
        name: dataclasses.replace(
            bundle,
            records=[
                dataclasses.replace(record, matrix=record.matrix.to("mps"))
                for record in bundle.records
            ],
        )
        for name, bundle in on_cpu.items()
    }
    reference = run(on_cpu, config)["targets"]["kv_cache.V"]["approximation"]
    result = run(on_mps, config)["targets"]["kv_cache.V"]["approximation"]
    for section in ("low_rank", "quantization"):
        assert result[section]["frobenius_error"] == pytest.approx(
            reference[section]["frobenius_error"], abs=1e-6
        )
    assert result["attention_aware"]["low_rank"]["attention_output_error"] == pytest.approx(
        reference["attention_aware"]["low_rank"]["attention_output_error"], abs=1e-6
    )
    assert result["low_rank"]["whitening"]["frobenius_error"] == pytest.approx(
        reference["low_rank"]["whitening"]["frobenius_error"], abs=1e-6
    )


def _offset_heavy(rows: int = 40, cols: int = 6, *, seed: int = 3) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    bias = 10 * torch.randn(cols, generator=generator, dtype=torch.float64)
    return torch.randn(rows, cols, generator=generator, dtype=torch.float64) + bias


def test_centered_low_rank_curve_matches_explicit_reconstructions() -> None:
    from tensor_spectra.approx.low_rank import center_columns, centered_low_rank_curve

    matrix = _offset_heavy()
    ranks = [1, 2, 3, 6]
    curve = centered_low_rank_curve(matrix, ranks, per_row_error=True)
    centered, mean = center_columns(matrix)
    for index, rank in enumerate(ranks):
        reconstruction = (truncated_svd(centered, rank) if rank < 6 else centered) + mean
        residual = matrix - reconstruction
        assert curve["frobenius_error"][index] == pytest.approx(
            float(torch.linalg.matrix_norm(residual) / torch.linalg.matrix_norm(matrix)), abs=1e-12
        )
        assert curve["spectral_error"][index] == pytest.approx(
            float(
                torch.linalg.matrix_norm(residual, ord=2) / torch.linalg.matrix_norm(matrix, ord=2)
            ),
            abs=1e-9,
        )
        expected_rows = torch.linalg.vector_norm(residual, dim=1) / torch.linalg.vector_norm(
            matrix, dim=1
        )
        torch.testing.assert_close(
            torch.tensor(curve["per_row_error"][index], dtype=torch.float64), expected_rows
        )
    assert curve["centered"] is True
    assert curve["k_0.95"] == 0  # the exact mean alone keeps over 95% of the energy
    uncentered = low_rank_curve(matrix, ranks)
    assert curve["frobenius_error"][0] < uncentered["frobenius_error"][0]


def test_centered_quantization_removes_the_offset_from_the_row_ranges() -> None:
    matrix = _offset_heavy()
    options = {"scheme": "affine", "granularity": "per_row"}
    plain = quantization_curve(matrix, [4], **options)
    centered = quantization_curve(matrix, [4], **options, center=True)
    assert centered["centered"] is True and "centered" not in plain
    assert centered["frobenius_error"][0] < plain["frobenius_error"][0] / 5


def test_factor_options_pairs_memory_and_sqrt_sigma_reconstruction() -> None:
    from tensor_spectra.approx.combined import FactorQuantization

    matrix = _known_spectrum()
    paired = combined_pareto(matrix, [1, 2], [4, 8], [8.0])
    assert "factors" not in paired and "left_bits" not in paired["surface"][0]

    left = FactorQuantization((4, 8), granularity="per_col")
    right = FactorQuantization((2, 4, 8), scheme="symmetric", granularity="per_row")
    crossed = combined_pareto(
        matrix, [1, 2], [4], [8.0], factorization="sqrt_sigma", left=left, right=right
    )
    assert len(crossed["surface"]) == 2 * 2 * 3
    point = next(
        item
        for item in crossed["surface"]
        if (item["rank"], item["left_bits"], item["right_bits"]) == (2, 8, 2)
    )
    assert point["bits"] is None
    assert point["factor_bits"] == (12 * 8 + 5 * 2) * 2
    # A: one affine scale per direction; B: one symmetric scale per direction.
    assert point["scale_zero_point_bits"] == 2 * 64 + 2 * 32
    assert crossed["factors"]["factorization"] == "sqrt_sigma"
    assert crossed["chosen_left_bits"][0] is not None

    # Both factorizations reconstruct the same matrix when quantization is negligible.
    fine = FactorQuantization((16,), granularity="per_tensor")
    for factorization in ("u_sigma", "sqrt_sigma"):
        exact = combined_pareto(
            matrix, [5], [16], [64.0], factorization=factorization, left=fine, right=fine
        )
        assert exact["surface"][0]["frobenius_error"] < 1e-3


def test_centered_combined_counts_the_mean_and_reports_occupied_levels() -> None:
    from tensor_spectra.approx.combined import FactorQuantization, _occupancy

    levels, entropy = _occupancy(torch.tensor([[0.0, 1.0], [0.0, 2.0], [0.0, 1.0], [0.0, 3.0]]))
    assert levels == [1, 3]
    assert entropy[0] == 0.0 and entropy[1] == pytest.approx(1.5)

    matrix = _offset_heavy()
    result = combined_pareto(
        matrix,
        [2],
        [4],
        [64.0],
        left=FactorQuantization((4,), granularity="per_tensor"),
        right=FactorQuantization((4,), granularity="per_tensor"),
        center=True,
        occupied_levels=True,
    )
    point = result["surface"][0]
    assert point["mean_bits"] == 6 * 32
    assert point["total_bits"] == point["factor_bits"] + point["scale_zero_point_bits"] + 6 * 32
    occupied = point["occupied_levels"]
    assert len(occupied["left"]) == len(occupied["right"]) == 2
    assert all(1 <= count <= 16 for count in occupied["left"] + occupied["right"])
    assert all(
        bits <= math.log2(count) + 1e-12
        for count, bits in zip(occupied["left"], occupied["left_entropy_bits"], strict=True)
    )
    plain = combined_pareto(matrix, [2], [4], [64.0], granularity="per_tensor")
    assert point["frobenius_error"] < plain["surface"][0]["frobenius_error"]


def test_orchestrated_centering_and_factor_options_reach_the_result() -> None:
    config = load_config(CONFIG_PATH)
    config.targets.selected = ["kv_cache.K"]
    config.approximation.center = "column"
    config.approximation.combined.factorization = "sqrt_sigma"
    config.approximation.combined.left.granularity = "per_col"
    config.approximation.combined.right.granularity = "per_row"
    config.approximation.combined.right.bits = [2, 4]
    config.approximation.combined.occupied_levels = True
    result = run(synthetic_bundles("golden", targets=("kv_cache.K",)), config)
    approximation = result["targets"]["kv_cache.K"]["approximation"]
    assert approximation["low_rank"]["centered"] is True
    assert approximation["quantization"]["centered"] is True
    factors = approximation["combined"]["factors"]
    assert factors["right"]["bits"] == [2, 4] and factors["left"]["bits"] == [2, 4, 8]
    assert factors["centered"] is True and factors["paired_bits"] is False
    from tensor_spectra.analysis.aggregate import aggregate_target

    aggregated = aggregate_target([result["targets"]["kv_cache.K"]], config)["approximation"]
    assert aggregated["low_rank"]["centered"] is True
    assert aggregated["combined"]["factors"] == factors
    # The target aggregate no longer presents the first record's choices as its own.
    assert "chosen_rank" not in approximation["combined"]
    shared = approximation["combined"]["shared"]
    assert shared["matrix_count"] == len(approximation["records"])
    assert len(shared["chosen_left_bits"]) == len(shared["budgets_bits_per_value"])
    assert any(bits is not None for bits in shared["chosen_right_bits"])
    assert len(aggregated["combined"]["shared"]["best_error"]) == len(
        shared["budgets_bits_per_value"]
    )
    record = approximation["records"][0]
    assert {"left_bits", "right_bits", "mean_bits", "occupied_levels"} <= record["combined"][
        "surface"
    ][0].keys()


def test_factor_options_without_bits_keep_paired_widths() -> None:
    config = load_config(CONFIG_PATH)
    config.targets.selected = ["kv_cache.K"]
    config.approximation.combined.left.granularity = "per_col"
    result = run(synthetic_bundles("golden", targets=("kv_cache.K",)), config)
    combined = result["targets"]["kv_cache.K"]["approximation"]["records"][0]["combined"]
    assert combined["factors"]["paired_bits"] is True
    assert all(point["bits"] is not None for point in combined["surface"])
    assert "left_bits" not in combined["surface"][0]


def test_occupied_levels_refuse_unquantized_widths() -> None:
    from tensor_spectra.config import ConfigError

    with pytest.raises(ConfigError, match="occupied_levels counts integer codes"):
        load_config(
            CONFIG_PATH,
            [
                "--approximation.quantization.bits",
                "[4, 32]",
                "--approximation.combined.occupied_levels",
                "true",
            ],
        )
