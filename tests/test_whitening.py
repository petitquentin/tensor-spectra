"""Activation-aware (whitened) low-rank approximation and its calibration data."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from tensor_spectra.analysis import run
from tensor_spectra.approx import truncated_svd, whitened_low_rank_curve
from tensor_spectra.approx.calibration import causal_probabilities, weighting_factor
from tensor_spectra.config import ConfigError, load_config
from tensor_spectra.extraction import CaptureError, capture_targets
from tensor_spectra.logging import read
from tensor_spectra.pipeline import run as pipeline_run
from tensor_spectra.testing import synthetic_bundles

CONFIG_PATH = Path(__file__).parent / "configs" / "tiny.yaml"
RANKS = [1, 2, 3, 4, 6]


def _relative(numerator: torch.Tensor, denominator: torch.Tensor) -> float:
    return float(torch.linalg.matrix_norm(numerator) / torch.linalg.matrix_norm(denominator))


def _correlated(rows: int, cols: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    mixing = torch.randn((cols, cols), generator=generator, dtype=torch.float64)
    scales = torch.logspace(0, -3, cols, dtype=torch.float64)
    return torch.randn((rows, cols), generator=generator, dtype=torch.float64) @ (mixing * scales)


def test_whitening_with_correlated_calibration_reduces_energy_rank() -> None:
    generator = torch.Generator().manual_seed(13)
    matrix = torch.randn((64, 16), generator=generator, dtype=torch.float64)
    calibration = _correlated(256, 16, seed=17)
    raw = whitened_low_rank_curve(matrix, RANKS, torch.eye(16, dtype=torch.float64))
    whitened = whitened_low_rank_curve(matrix, RANKS, weighting_factor(calibration, "right"))
    assert whitened["k_0.95"] < raw["k_0.95"]


@pytest.mark.parametrize("side", ["left", "right"])
def test_sample_and_gram_factors_give_the_same_curve(side: str) -> None:
    matrix = _correlated(12, 10, seed=3)
    dimension = matrix.shape[1] if side == "right" else matrix.shape[0]
    few = _correlated(dimension - 4, dimension, seed=5)  # fewer samples: the samples are F
    many = torch.cat([few, torch.zeros((dimension, dimension), dtype=torch.float64)])
    by_samples = whitened_low_rank_curve(matrix, RANKS, weighting_factor(few, side), side=side)
    by_gram = whitened_low_rank_curve(matrix, RANKS, weighting_factor(many, side), side=side)
    for key in ("frobenius_error", "spectral_error"):
        assert by_gram[key] == pytest.approx(by_samples[key], abs=1e-10)


def test_whitened_error_is_optimal_in_the_weighted_norm() -> None:
    matrix = _correlated(20, 12, seed=7)
    samples = _correlated(40, 12, seed=11)
    curve = whitened_low_rank_curve(matrix, RANKS, weighting_factor(samples, "right"))
    for rank, whitened in zip(RANKS, curve["frobenius_error"], strict=True):
        plain = truncated_svd(matrix, rank)
        assert whitened <= _relative((matrix - plain) @ samples.T, matrix @ samples.T) + 1e-12


def _whitening_config(*targets: str):
    config = load_config(CONFIG_PATH)
    config.targets.selected = list(targets)
    config.approximation.low_rank.ranks = RANKS
    config.approximation.low_rank.whiten = True
    config.cross_layer.enabled = False
    return config


def test_key_whitening_measures_the_logit_error_of_every_reading_query_head() -> None:
    config = _whitening_config("queries.Q", "kv_cache.K", "kv_cache.V", "hidden_states")
    bundles = synthetic_bundles("golden", targets=config.targets.selected, seed=config.seed)
    result = run(bundles, config)["targets"]

    queries = [record for record in bundles["queries.Q"].records if record.layer == 0]
    group = len(queries) // sum(1 for r in bundles["kv_cache.K"].records if r.layer == 0)
    for target in ("kv_cache.K", "kv_cache.V"):
        records = result[target]["approximation"]["records"]
        aggregate = result[target]["approximation"]["low_rank"]["whitening"]
        assert aggregate["applied"] is True
        for record in records:
            if record["layer"] != 0:
                continue
            whitening = record["low_rank"]["whitening"]
            assert whitening["applied"] is True
            unit = record["unit"]
            readers = queries[unit * group : (unit + 1) * group]
            key = bundles["kv_cache.K"].records[unit].matrix.double()
            matrix = bundles[target].records[unit].matrix.double()
            for rank, whitened in zip(
                whitening["ranks"], whitening["frobenius_error"], strict=True
            ):
                residual = matrix - truncated_svd(matrix, rank)
                if target == "kv_cache.K":
                    # Weighted by the reading queries: ||Q (K - K_hat)^T|| / ||Q K^T||.
                    stacked = torch.cat([reader.matrix.double() for reader in readers])
                    plain = _relative(stacked @ residual.T, stacked @ matrix.T)
                    # The optimal K_hat = [K Q^T]_k (Q^T)^+ attains the reported error.
                    best = truncated_svd(matrix @ stacked.T, rank) @ torch.linalg.pinv(stacked.T)
                    attained = _relative(stacked @ (matrix - best).T, stacked @ matrix.T)
                else:
                    # Weighted by their causal attention: ||A (V - V_hat)|| / ||A V||.
                    attention = torch.cat(
                        [causal_probabilities(reader.matrix, key) for reader in readers]
                    )
                    plain = _relative(attention @ residual, attention @ matrix)
                    # The optimal V_hat = A^+ [A V]_k attains the reported error.
                    best = torch.linalg.pinv(attention) @ truncated_svd(attention @ matrix, rank)
                    attained = _relative(attention @ (matrix - best), attention @ matrix)
                assert whitened == pytest.approx(attained, abs=1e-9)
                assert whitened <= plain + 1e-10
        sources = {record["low_rank"]["whitening"]["source"] for record in records}
        assert sources == {"queries.Q" if target == "kv_cache.K" else "attention probabilities"}

    hidden = result["hidden_states"]["approximation"]["low_rank"]["whitening"]
    assert hidden == {
        "applied": False,
        "reason": "no input-weighted norm is defined for this target",
    }
    # The raw curve is kept next to the whitened one.
    assert "frobenius_error" in result["kv_cache.K"]["approximation"]["low_rank"]


@pytest.mark.parametrize(
    ("selected", "extra", "message"),
    [
        (["kv_cache.K"], [], "requires queries.Q"),
        (["queries.Q", "kv_cache.V"], [], "requires kv_cache.K"),
        (
            ["queries.Q", "kv_cache.K"],
            ["--targets.kv_cache.source", "hooks", "--targets.kv_cache.rope", "pre"],
            "post-RoPE",
        ),
    ],
)
def test_kv_whitening_configuration_requires_its_calibration(selected, extra, message) -> None:
    with pytest.raises(ConfigError, match=message):
        load_config(
            CONFIG_PATH,
            [
                "--targets.selected",
                f"[{', '.join(selected)}]",
                "--approximation.low_rank.whiten",
                "true",
                *extra,
            ],
        )


def _tiny_llama() -> LlamaForCausalLM:
    torch.manual_seed(5)
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
        )
    ).eval()


def test_weight_whitening_captures_each_projection_input() -> None:
    model = _tiny_llama()
    config = _whitening_config("weights.q_proj", "weights.o_proj", "weights.down_proj")
    input_ids = torch.tensor([[1, 5, 9, 2, 7, 3, 11, 4]])

    with pytest.raises(CaptureError, match="calibration inputs"):
        capture_targets(model, None, config)

    expected: dict[tuple[int, str], torch.Tensor] = {}
    handles = []
    for index, layer in enumerate(model.model.layers):
        for name, module in (
            ("q_proj", layer.self_attn.q_proj),
            ("o_proj", layer.self_attn.o_proj),
            ("down_proj", layer.mlp.down_proj),
        ):
            handles.append(
                module.register_forward_pre_hook(
                    lambda _m, args, key=(index, name): expected.__setitem__(
                        key, args[0][0].detach().float()
                    )
                )
            )
    bundles = capture_targets(model, input_ids, config)
    for handle in handles:
        handle.remove()

    head_dim = 16 // 4
    for target, name in (
        ("weights.q_proj", "q_proj"),
        ("weights.o_proj", "o_proj"),
        ("weights.down_proj", "down_proj"),
    ):
        bundle = bundles[target]
        assert bundle.calibration is not None
        assert set(bundle.calibration) == {(r.layer, r.unit) for r in bundle.records}
        for record in bundle.records:
            inputs = bundle.calibration[(record.layer, record.unit)]
            reference = expected[(record.layer, name)]
            if name == "o_proj":
                # Each o_proj head block only reads its own slice of the attention output.
                reference = reference[:, record.unit * head_dim : (record.unit + 1) * head_dim]
            torch.testing.assert_close(inputs, reference)
            assert inputs.shape == (8, record.matrix.shape[1])

    result = run(bundles, config)["targets"]["weights.o_proj"]["approximation"]["low_rank"]
    assert result["whitening"]["applied"] is True
    assert result["whitening"]["source"] == "o_proj inputs"


def test_cache_and_weights_can_be_whitened_in_the_same_capture() -> None:
    model = _tiny_llama()
    config = _whitening_config("queries.Q", "kv_cache.K", "kv_cache.V", "weights.v_proj")
    bundles = capture_targets(model, torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]]), config)
    assert bundles["kv_cache.K"].calibration is None
    calibration = bundles["weights.v_proj"].calibration
    assert calibration is not None
    assert all(inputs.device.type == "cpu" for inputs in calibration.values())

    targets = run(bundles, config)["targets"]
    for target, source in (
        ("kv_cache.K", "queries.Q"),
        ("kv_cache.V", "attention probabilities"),
        ("weights.v_proj", "v_proj inputs"),
    ):
        whitening = targets[target]["approximation"]["low_rank"]["whitening"]
        assert whitening["applied"] is True
        assert whitening["source"] == source


def test_model_only_run_reads_one_sample_to_whiten_weights(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    config = load_config(
        CONFIG_PATH,
        [
            "--output.dir",
            str(tmp_path),
            "--output.save_sidecar_npz",
            "false",
            "--targets.selected",
            "[weights.k_proj]",
            "--data.sequence_lengths",
            "[8]",
            "--approximation.low_rank.whiten",
            "true",
            "--cross_layer.enabled",
            "false",
        ],
    )
    outcome = pipeline_run.run_pipeline(config)
    document = read(outcome.output_path)
    target = document["model_level"]["targets"]["weights.k_proj"]
    whitening = target["approximation"]["low_rank"]["whitening"]
    assert whitening["applied"] is True
    assert whitening["source"] == "k_proj inputs"
    assert {
        record["low_rank"]["whitening"]["sample_count"]
        for record in target["approximation"]["records"]
    } == {8}
    assert document["failures"] == []
