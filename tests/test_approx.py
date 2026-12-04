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
