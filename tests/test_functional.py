from __future__ import annotations

from itertools import pairwise
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from tensor_spectra.analysis import run
from tensor_spectra.approx import (
    analyze_attention_aware,
    causal_attention,
    quantize_dequantize,
    truncated_svd,
)
from tensor_spectra.config import ConfigError, load_config
from tensor_spectra.extraction import MatrixRecord, TargetBundle, capture_targets

CONFIG_PATH = Path(__file__).parent / "configs" / "tiny.yaml"


def _bundle(target: str, matrices: list[list[torch.Tensor]]) -> TargetBundle:
    records = [
        MatrixRecord(
            target=target,
            layer=layer,
            unit=unit,
            matrix=matrix.float(),
            axes={"rows": "tokens", "cols": "channels"},
            flags={"rope_applied": target != "kv_cache.V", "hook_point": None},
        )
        for layer, layer_matrices in enumerate(matrices)
        for unit, matrix in enumerate(layer_matrices)
    ]
    first = records[0].matrix
    return TargetBundle(
        target=target,
        static=False,
        records=records,
        meta={
            "n_layers": len(matrices),
            "n_units": len(matrices[0]),
            "R": first.shape[0],
            "C": first.shape[1],
            "runtime_dtype": "float32",
            "kernel_forced": False,
        },
    )


def _functional_config():
    config = load_config(CONFIG_PATH)
    config.targets.selected = ["queries.Q", "kv_cache.K", "kv_cache.V"]
    config.approximation.low_rank.ranks = [1, 2, 4]
    config.approximation.quantization.bits = [2, 4, 8, 32]
    config.approximation.quantization.granularity = "per_tensor"
    config.approximation.attention_aware.enabled = True
    config.cross_layer.enabled = False
    return config


def _direct_errors(q, k, v, approx_k, approx_v) -> tuple[float, float]:
    logits, output = causal_attention(q, k, v)
    approx_logits, approx_output = causal_attention(q, approx_k, approx_v)
    return (
        float(torch.linalg.matrix_norm(logits - approx_logits) / torch.linalg.matrix_norm(logits)),
        float(torch.linalg.matrix_norm(output - approx_output) / torch.linalg.matrix_norm(output)),
    )


def test_attention_aware_errors_are_raw_measurements_and_zero_at_full_fidelity() -> None:
    generator = torch.Generator().manual_seed(51)
    queries = [[torch.randn((8, 4), generator=generator) for _ in range(2)]]
    keys = [[torch.randn((8, 4), generator=generator) for _ in range(2)]]
    values = [[torch.randn((8, 4), generator=generator) for _ in range(2)]]
    bundles = {
        "queries.Q": _bundle("queries.Q", queries),
        "kv_cache.K": _bundle("kv_cache.K", keys),
        "kv_cache.V": _bundle("kv_cache.V", values),
    }
    config = _functional_config()
    result = analyze_attention_aware(bundles, config)

    assert result["enabled"] is True
    quantization = config.approximation.quantization
    for record in result["records"]:
        q = queries[0][record["query_unit"]].double()
        k = keys[0][record["kv_unit"]].double()
        v = values[0][record["kv_unit"]].double()
        # Each reported point is the error measured at that rank / bit width, not a
        # best-so-far envelope.
        for index, rank in enumerate(record["low_rank"]["ranks"]):
            logit, output = _direct_errors(q, k, v, truncated_svd(k, rank), truncated_svd(v, rank))
            assert record["low_rank"]["logit_error"][index] == pytest.approx(logit, abs=1e-9)
            assert record["low_rank"]["attention_output_error"][index] == pytest.approx(
                output, abs=1e-9
            )
        for index, bits in enumerate(record["quantization"]["bits"]):
            options = {"scheme": quantization.scheme, "granularity": quantization.granularity}
            logit, output = _direct_errors(
                q,
                k,
                v,
                quantize_dequantize(k, bits, **options).value,
                quantize_dequantize(v, bits, **options).value,
            )
            assert record["quantization"]["logit_error"][index] == pytest.approx(logit, abs=1e-9)
            assert record["quantization"]["attention_output_error"][index] == pytest.approx(
                output, abs=1e-9
            )
        # Truncation residuals only lose orthogonal terms: low-rank logit error is
        # non-increasing in the rank, without any post-processing.
        logit_curve = record["low_rank"]["logit_error"]
        assert all(b <= a + 1e-12 for a, b in pairwise(logit_curve))

    for section in ("low_rank", "quantization"):
        for metric in ("logit_error", "attention_output_error"):
            assert result[section][metric][-1] == pytest.approx(0.0, abs=1e-12)

    analyzed = run(list(bundles.values()), config)
    for target in ("kv_cache.K", "kv_cache.V"):
        attached = analyzed["targets"][target]["approximation"]["attention_aware"]
        assert attached["enabled"] is True
        assert attached["low_rank"] == result["low_rank"]


def test_separate_kv_measures_output_errors_with_one_operand_approximated(monkeypatch) -> None:
    from tensor_spectra.analysis.aggregate import aggregate_target
    from tensor_spectra.approx import functional

    # One approximation per batch: the exact operand (a stack of one) is shared by every batch.
    monkeypatch.setattr(functional, "_ATTENTION_BATCH_BYTES", 1)
    generator = torch.Generator().manual_seed(53)
    queries = [[torch.randn((8, 4), generator=generator) for _ in range(4)]]
    keys = [[torch.randn((8, 4), generator=generator) for _ in range(2)]]
    values = [[torch.randn((8, 4), generator=generator) for _ in range(2)]]
    bundles = {
        "queries.Q": _bundle("queries.Q", queries),
        "kv_cache.K": _bundle("kv_cache.K", keys),
        "kv_cache.V": _bundle("kv_cache.V", values),
    }
    config = _functional_config()
    config.approximation.attention_aware.separate_kv = True
    result = analyze_attention_aware(bundles, config)

    options = {
        "scheme": config.approximation.quantization.scheme,
        "granularity": config.approximation.quantization.granularity,
    }
    for record in result["records"]:
        q = queries[0][record["query_unit"]].double()
        k = keys[0][record["kv_unit"]].double()
        v = values[0][record["kv_unit"]].double()
        approximations = {
            "low_rank": [
                (truncated_svd(k, rank), truncated_svd(v, rank))
                for rank in record["low_rank"]["ranks"]
            ],
            "quantization": [
                (
                    quantize_dequantize(k, bits, **options).value,
                    quantize_dequantize(v, bits, **options).value,
                )
                for bits in record["quantization"]["bits"]
            ],
        }
        for section, pairs in approximations.items():
            curves = record[section]
            for index, (approx_k, approx_v) in enumerate(pairs):
                for name, operands in (
                    ("attention_output_error", (approx_k, approx_v)),
                    ("attention_output_error_keys_only", (approx_k, v)),
                    ("attention_output_error_values_only", (k, approx_v)),
                ):
                    _, expected = _direct_errors(q, k, v, *operands)
                    assert curves[name][index] == pytest.approx(expected, abs=1e-9)

    default = analyze_attention_aware(bundles, _functional_config())
    for section in ("low_rank", "quantization"):
        assert "attention_output_error_keys_only" not in default[section]
        assert result[section]["attention_output_error"] == pytest.approx(
            default[section]["attention_output_error"], abs=1e-12
        )
    analyzed = run(list(bundles.values()), config)["targets"]["kv_cache.V"]
    aggregated = aggregate_target([analyzed], config)["approximation"]["attention_aware"]
    assert aggregated["low_rank"]["attention_output_error_values_only"]["mean"] == pytest.approx(
        result["low_rank"]["attention_output_error_values_only"]
    )


def test_separate_kv_requires_the_values() -> None:
    with pytest.raises(ConfigError, match=r"separate_kv measures attention outputs"):
        load_config(
            CONFIG_PATH,
            [
                "--targets.selected",
                "[queries.Q, kv_cache.K]",
                "--approximation.attention_aware.enabled",
                "true",
                "--approximation.attention_aware.separate_kv",
                "true",
            ],
        )


def test_attention_aware_maps_gqa_query_heads_to_distinct_kv_heads() -> None:
    generator = torch.Generator().manual_seed(61)
    queries = [[torch.randn((6, 4), generator=generator) for _ in range(4)]]
    keys = [[torch.randn((6, 4), generator=generator) for _ in range(2)]]
    values = [[torch.randn((6, 4), generator=generator) for _ in range(2)]]
    bundles = {
        "queries.Q": _bundle("queries.Q", queries),
        "kv_cache.K": _bundle("kv_cache.K", keys),
        "kv_cache.V": _bundle("kv_cache.V", values),
    }
    result = analyze_attention_aware(bundles, _functional_config())
    assert [record["kv_unit"] for record in result["records"]] == [0, 0, 1, 1]


def test_attention_aware_configuration_requires_queries() -> None:
    with pytest.raises(ConfigError, match=r"requires 'queries\.Q'"):
        load_config(
            CONFIG_PATH,
            [
                "--targets.selected",
                "[kv_cache.K]",
                "--approximation.attention_aware.enabled",
                "true",
            ],
        )


def test_pre_and_post_rope_hook_captures_report_different_spectra() -> None:
    torch.manual_seed(71)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
        )
    ).eval()
    config = load_config(CONFIG_PATH)
    config.targets.selected = ["kv_cache.K"]
    config.targets.kv_cache.source = "hooks"
    config.data.sequence_lengths = [8]
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])

    config.targets.kv_cache.rope = "pre"
    pre_rope = capture_targets(model, input_ids, config)["kv_cache.K"]
    config.targets.kv_cache.rope = "post"
    post_rope = capture_targets(model, input_ids, config)["kv_cache.K"]

    assert all(record.flags["rope_applied"] is False for record in pre_rope.records)
    assert all(record.flags["rope_applied"] is True for record in post_rope.records)
    assert any(
        not torch.allclose(
            torch.linalg.svdvals(before.matrix.double()),
            torch.linalg.svdvals(after.matrix.double()),
            rtol=1e-7,
            atol=1e-9,
        )
        for before, after in zip(pre_rope.records, post_rope.records, strict=True)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_attention_aware_accepts_accelerator_resident_bundles() -> None:
    from dataclasses import replace

    from golden.harness import diff, normalize
    from tensor_spectra.testing import synthetic_bundles

    config = load_config(
        CONFIG_PATH,
        [
            "--targets.selected",
            "[kv_cache.K, kv_cache.V, queries.Q]",
            "--approximation.attention_aware.enabled",
            "true",
        ],
    )
    cpu_bundles = synthetic_bundles("golden", targets=("queries.Q", "kv_cache.K", "kv_cache.V"))
    cuda_bundles = {
        name: replace(
            bundle,
            records=[replace(record, matrix=record.matrix.cuda()) for record in bundle.records],
        )
        for name, bundle in cpu_bundles.items()
    }
    expected = analyze_attention_aware(cpu_bundles, config)
    actual = analyze_attention_aware(cuda_bundles, config)
    assert diff(normalize(expected), normalize(actual)) == []


@pytest.mark.parametrize("block", [1, 7, 16, 40])
def test_blocked_causal_outputs_match_the_full_masked_softmax(block) -> None:
    from tensor_spectra.approx.functional import _causal_outputs

    generator = torch.Generator().manual_seed(3)
    tokens, channels = 37, 8
    queries = torch.randn(tokens, channels, generator=generator, dtype=torch.float64)
    keys = torch.randn(3, tokens, channels, generator=generator, dtype=torch.float64)
    values = torch.randn(3, tokens, channels, generator=generator, dtype=torch.float64)
    mask = torch.triu(torch.ones(block, block, dtype=torch.bool), diagonal=1)

    blocked = _causal_outputs(queries, keys, values, mask)

    for index in range(3):
        _, expected = causal_attention(queries, keys[index], values[index])
        torch.testing.assert_close(blocked[index], expected, rtol=1e-12, atol=1e-12)


def test_centered_attention_aware_errors_add_the_mean_back() -> None:
    generator = torch.Generator().manual_seed(71)
    offset = 6 * torch.randn(4, generator=generator)
    queries = [[torch.randn((8, 4), generator=generator)]]
    keys = [[torch.randn((8, 4), generator=generator) + offset]]
    values = [[torch.randn((8, 4), generator=generator) + offset]]
    bundles = {
        "queries.Q": _bundle("queries.Q", queries),
        "kv_cache.K": _bundle("kv_cache.K", keys),
        "kv_cache.V": _bundle("kv_cache.V", values),
    }
    config = _functional_config()
    config.approximation.center = "column"
    result = analyze_attention_aware(bundles, config)
    assert result["centered"] is True

    record = result["records"][0]
    q, k, v = queries[0][0].double(), keys[0][0].double(), values[0][0].double()
    k_mean, v_mean = k.mean(dim=0), v.mean(dim=0)
    rank_index = record["low_rank"]["ranks"].index(1)
    logit, output = _direct_errors(
        q,
        k,
        v,
        truncated_svd(k - k_mean, 1) + k_mean,
        truncated_svd(v - v_mean, 1) + v_mean,
    )
    assert record["low_rank"]["logit_error"][rank_index] == pytest.approx(logit, abs=1e-9)
    assert record["low_rank"]["attention_output_error"][rank_index] == pytest.approx(
        output, abs=1e-9
    )
    bits_index = record["quantization"]["bits"].index(4)
    options = {"scheme": "affine", "granularity": "per_tensor"}
    logit, _ = _direct_errors(
        q,
        k,
        v,
        quantize_dequantize(k - k_mean, 4, **options).value + k_mean,
        quantize_dequantize(v - v_mean, 4, **options).value + v_mean,
    )
    assert record["quantization"]["logit_error"][bits_index] == pytest.approx(logit, abs=1e-9)
    for section in ("low_rank", "quantization"):
        assert result[section]["logit_error"][-1] == pytest.approx(0.0, abs=1e-12)


def test_centering_is_refused_with_whitened_curves() -> None:
    with pytest.raises(ConfigError, match=r"approximation\.center does not apply"):
        load_config(
            CONFIG_PATH,
            [
                "--targets.selected",
                "[queries.Q, kv_cache.K]",
                "--approximation.low_rank.whiten",
                "true",
                "--approximation.center",
                "column",
            ],
        )


def test_pre_rope_key_approximation_is_rotated_before_the_logits() -> None:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(5)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            eos_token_id=0,
            attn_implementation="eager",
        )
    ).eval()
    with torch.no_grad():
        model.model.layers[0].self_attn.k_proj.bias.normal_(std=3.0)
    config = _functional_config()
    config.targets.kv_cache.source = "hooks"
    config.targets.kv_cache.rope = "pre"
    config.targets.queries.rope = "pre"
    config.approximation.attention_aware.key_space = "pre"
    config.approximation.center = "column"
    input_ids = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]])
    bundles = capture_targets(model, input_ids, config)
    result = analyze_attention_aware(bundles, config)
    assert result["key_space"] == "pre" and result["centered"] is True

    rotate = bundles["kv_cache.K"].rotations[0]
    for record in result["records"]:
        q = bundles["queries.Q"].rotations[0](
            bundles["queries.Q"].records[record["query_unit"]].matrix.double()
        )
        k_pre = bundles["kv_cache.K"].records[record["kv_unit"]].matrix.double()
        v = bundles["kv_cache.V"].records[record["kv_unit"]].matrix.double()
        k_mean, v_mean = k_pre.mean(dim=0), v.mean(dim=0)
        for index, rank in enumerate(record["low_rank"]["ranks"]):
            if rank >= 4:
                continue
            logit, output = _direct_errors(
                q,
                rotate(k_pre),
                v,
                rotate(truncated_svd(k_pre - k_mean, rank) + k_mean),
                truncated_svd(v - v_mean, rank) + v_mean,
            )
            assert record["low_rank"]["logit_error"][index] == pytest.approx(logit, abs=1e-9)
            assert record["low_rank"]["attention_output_error"][index] == pytest.approx(
                output, abs=1e-9
            )
    for section in ("low_rank", "quantization"):
        assert result[section]["logit_error"][-1] == pytest.approx(0.0, abs=1e-12)

    from tensor_spectra.analysis.aggregate import aggregate_target

    analyzed = run(bundles, config)["targets"]["kv_cache.K"]
    aggregated = aggregate_target([analyzed], config)["approximation"]["attention_aware"]
    assert aggregated["key_space"] == "pre" and aggregated["centered"] is True


def test_key_space_must_match_the_captured_rope_side() -> None:
    attention = [
        "--targets.selected",
        "[queries.Q, kv_cache.K]",
        "--approximation.attention_aware.enabled",
        "true",
    ]
    with pytest.raises(ConfigError, match=r"set targets\.kv_cache\.rope to 'pre'"):
        load_config(CONFIG_PATH, [*attention, "--approximation.attention_aware.key_space", "pre"])
    with pytest.raises(ConfigError, match="need post-RoPE queries and keys"):
        load_config(
            CONFIG_PATH,
            [
                *attention,
                "--targets.kv_cache.source",
                "hooks",
                "--targets.kv_cache.rope",
                "pre",
            ],
        )


def _reference_attention(q, k, v, scaling, window, softcap):
    """Attention written out directly from the Hugging Face definitions."""
    logits = (q @ k.T) * scaling
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    rows = torch.arange(q.shape[0])[:, None]
    columns = torch.arange(k.shape[0])[None, :]
    hidden = columns > rows
    if window is not None:
        hidden |= columns <= rows - window
    return torch.softmax(logits.masked_fill(hidden, -torch.inf), dim=-1) @ v


@pytest.mark.parametrize("block", [1, 4, 7, 16, 40])
@pytest.mark.parametrize(
    ("scaling", "window", "softcap"),
    [(0.2, None, None), (None, 5, None), (None, None, 1.5), (0.7, 9, 2.0), (None, 64, None)],
)
def test_blocked_outputs_follow_the_attention_spec(block, scaling, window, softcap) -> None:
    from tensor_spectra.approx.functional import _causal_outputs
    from tensor_spectra.extraction import AttentionSpec

    spec = AttentionSpec(scaling=scaling, sliding_window=window, softcap=softcap)
    generator = torch.Generator().manual_seed(17)
    tokens, channels = 37, 8
    queries = torch.randn(tokens, channels, generator=generator, dtype=torch.float64)
    keys = torch.randn(3, tokens, channels, generator=generator, dtype=torch.float64)
    values = torch.randn(3, tokens, channels, generator=generator, dtype=torch.float64)
    mask = torch.triu(torch.ones(block, block, dtype=torch.bool), diagonal=1)

    blocked = _causal_outputs(queries, keys, values, mask, spec)

    for index in range(3):
        expected = _reference_attention(
            queries, keys[index], values[index], spec.scale(channels), window, softcap
        )
        torch.testing.assert_close(blocked[index], expected, rtol=1e-12, atol=1e-12)
        _, full = causal_attention(queries, keys[index], values[index], spec)
        torch.testing.assert_close(full, expected, rtol=1e-12, atol=1e-12)


def test_default_attention_spec_is_bit_identical_to_no_spec() -> None:
    from tensor_spectra.approx.functional import _causal_outputs
    from tensor_spectra.extraction import AttentionSpec

    generator = torch.Generator().manual_seed(4)
    queries = torch.randn(20, 8, generator=generator, dtype=torch.float64)
    keys = torch.randn(2, 20, 8, generator=generator, dtype=torch.float64)
    values = torch.randn(2, 20, 8, generator=generator, dtype=torch.float64)
    mask = torch.triu(torch.ones(7, 7, dtype=torch.bool), diagonal=1)
    plain = _causal_outputs(queries, keys, values, mask)
    for spec in (AttentionSpec(), AttentionSpec(scaling=8**-0.5)):
        assert spec.is_default(8)
        assert torch.equal(_causal_outputs(queries, keys, values, mask, spec), plain)


def _windowed_model(family: str):
    """Tiny eager models whose attention departs from plain causal 1/sqrt(d) softmax."""
    import transformers

    common = {
        "vocab_size": 64,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "attn_implementation": "eager",
    }
    if family == "gemma2":
        config = transformers.Gemma2Config(
            **common,
            sliding_window=4,
            query_pre_attn_scalar=9,
            attn_logit_softcapping=0.7,
        )
        return transformers.Gemma2ForCausalLM(config)
    if family == "mistral":
        return transformers.MistralForCausalLM(
            transformers.MistralConfig(**common, sliding_window=3)
        )
    config = transformers.Qwen2Config(
        **common, use_sliding_window=True, sliding_window=3, max_window_layers=1, eos_token_id=0
    )
    return transformers.Qwen2ForCausalLM(config)


@pytest.mark.parametrize("family", ["gemma2", "mistral", "qwen2"])
def test_recomputed_attention_matches_the_model_output(family: str) -> None:
    """Captured Q/K/V attended with each layer's spec give the model's attention output."""
    torch.manual_seed(23)
    model = _windowed_model(family).eval()
    # Default initializations give near-uniform attention, where windows and soft-caps barely
    # matter: make the logits large enough for the plain-attention check below to fail.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if any(f"{kind}_proj.weight" in name for kind in "qkv"):
                parameter.normal_(std=1.0)
    config = _functional_config()
    config.targets.kv_cache.source = "hooks"
    input_ids = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6, 5, 3]])
    attended: dict[int, torch.Tensor] = {}
    handles = [
        layer.self_attn.o_proj.register_forward_pre_hook(
            lambda module, args, index=index: attended.__setitem__(index, args[0].detach())
        )
        for index, layer in enumerate(model.model.layers)
    ]
    try:
        bundles = capture_targets(model, input_ids, config)
        with torch.no_grad():
            model(input_ids)
    finally:
        for handle in handles:
            handle.remove()
    specs = bundles["queries.Q"].attention
    assert specs is not None and bundles["kv_cache.K"].attention == specs
    if family == "gemma2":
        assert specs[0].scaling == pytest.approx(9**-0.5) and specs[0].softcap == 0.7
        assert {specs[0].sliding_window, specs[1].sliding_window} == {4, None}
    elif family == "mistral":
        assert all(spec.sliding_window == 3 for spec in specs.values())
    else:
        assert [specs[layer].sliding_window for layer in (0, 1)] == [None, 3]

    queries, keys, values = (bundles[name] for name in ("queries.Q", "kv_cache.K", "kv_cache.V"))
    group = len(queries.records) // len(keys.records)
    for layer, output in attended.items():
        heads = output[0].view(input_ids.shape[1], 4, 4)
        for head in range(4):
            q = next(r for r in queries.records if (r.layer, r.unit) == (layer, head)).matrix
            kv = (layer, head // group)
            k = next(r for r in keys.records if (r.layer, r.unit) == kv).matrix
            v = next(r for r in values.records if (r.layer, r.unit) == kv).matrix
            _, recomputed = causal_attention(q, k, v, specs[layer])
            torch.testing.assert_close(recomputed.float(), heads[:, head], rtol=1e-4, atol=1e-5)
            if not specs[layer].is_default(4):
                _, plain = causal_attention(q, k, v)
                assert not torch.allclose(plain.float(), heads[:, head], atol=1e-4)

    result = analyze_attention_aware(bundles, config)
    assert [entry["layer"] for entry in result["attention_model"]] == [0, 1]
    assert result["attention_model"][0]["scaling"] == pytest.approx(specs[0].scale(4))
    from tensor_spectra.analysis.aggregate import aggregate_target

    analyzed = run(bundles, config)["targets"]["kv_cache.K"]
    aggregated = aggregate_target([analyzed], config)["approximation"]["attention_aware"]
    assert aggregated["attention_model"] == result["attention_model"]


def test_unsupported_attention_skips_only_what_recomputes_attention() -> None:
    from dataclasses import replace

    from tensor_spectra.analysis.aggregate import aggregate_target
    from tensor_spectra.extraction import AttentionSpec

    generator = torch.Generator().manual_seed(8)
    matrices = [[torch.randn((8, 4), generator=generator)] for _ in range(2)]
    sinks = {0: AttentionSpec(), 1: AttentionSpec(unsupported="attention sinks")}
    bundles = {
        "queries.Q": _bundle("queries.Q", matrices),
        "kv_cache.K": replace(_bundle("kv_cache.K", matrices), attention=sinks),
        "kv_cache.V": _bundle("kv_cache.V", matrices),
    }
    config = _functional_config()
    config.approximation.low_rank.whiten = True
    reason = "layer 1 uses attention sinks, which attention recomputation does not model"

    # Attention outputs are skipped; logit errors, which do not recompute attention, are kept.
    result = analyze_attention_aware(bundles, config)
    without_values = analyze_attention_aware(
        {name: bundles[name] for name in ("queries.Q", "kv_cache.K")}, config
    )
    assert result["enabled"] is True and result["has_values"] is True
    assert result["attention_output_reason"] == reason
    assert "attention_output_reason" not in without_values
    for section in ("low_rank", "quantization"):
        assert result[section]["logit_error"] == without_values[section]["logit_error"]
        assert all(value is None for value in result[section]["attention_output_error"])

    # Value whitening is skipped with the same reason; the rest of kv_cache.V is analyzed.
    targets = run(bundles, config)["targets"]
    values = targets["kv_cache.V"]
    assert values["approximation"]["low_rank"]["whitening"] == {"enabled": False, "reason": reason}
    assert all(
        record["low_rank"]["whitening"] == {"enabled": False, "reason": reason}
        for record in values["approximation"]["records"]
    )
    assert values["approximation"]["low_rank"]["frobenius_error"]
    assert targets["kv_cache.K"]["approximation"]["low_rank"]["whitening"]["enabled"] is True
    aggregated = aggregate_target([targets["kv_cache.K"]], config)["approximation"]
    assert aggregated["attention_aware"]["attention_output_reason"] == reason


def test_sliding_window_cache_is_refused_with_a_pointer_to_hooks() -> None:
    from tensor_spectra.extraction import CaptureError

    torch.manual_seed(2)
    model = _windowed_model("gemma2").eval()
    config = load_config(CONFIG_PATH)
    config.targets.selected = ["kv_cache.K"]
    input_ids = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6, 5, 3]])
    with pytest.raises(CaptureError, match="source: hooks"):
        capture_targets(model, input_ids, config)
