from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedModel
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from tensor_spectra.analysis import run as analyze_targets
from tensor_spectra.cli import runner
from tensor_spectra.config import ConfigError, load_config
from tensor_spectra.extraction import (
    CaptureError,
    UnsupportedTargetError,
    capture_targets,
    default_registry,
)
from tensor_spectra.logging import read
from tensor_spectra.pipeline import run as pipeline_run
from tensor_spectra.spectral import randomized_singular_values

CONFIG_PATH = Path(__file__).parent / "configs" / "tiny.yaml"


def _config():
    return load_config(CONFIG_PATH)


def _model(*, kv_heads: int = 2) -> LlamaForCausalLM:
    torch.manual_seed(11)
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=kv_heads,
            head_dim=4,
            attn_implementation="sdpa",
        )
    ).eval()


@pytest.mark.parametrize("kv_heads", [2, 4])
def test_all_activation_target_shapes_and_semantics_for_gqa_and_mha(kv_heads: int) -> None:
    config = _config()
    config.data.sequence_lengths = [5]
    config.targets.selected = [
        "kv_cache.K",
        "kv_cache.V",
        "queries.Q",
        "hidden_states",
        "mlp_activations",
        "attention_probs",
    ]
    model = _model(kv_heads=kv_heads)
    bundles = capture_targets(model, torch.tensor([[1, 2, 3, 4, 5]]), config)

    assert bundles["kv_cache.K"].meta["n_units"] == kv_heads
    assert bundles["kv_cache.K"].records[0].matrix.shape == (5, 4)
    assert bundles["queries.Q"].meta["n_units"] == 4
    assert bundles["queries.Q"].records[0].matrix.shape == (5, 4)
    assert bundles["hidden_states"].records[0].matrix.shape == (5, 16)
    assert bundles["mlp_activations"].records[0].matrix.shape == (5, 32)
    assert bundles["attention_probs"].records[0].matrix.shape == (5, 5)
    assert bundles["attention_probs"].records[0].axes == {
        "rows": "query_tokens",
        "cols": "key_tokens",
    }
    assert all(
        record.axes == {"rows": "tokens", "cols": "channels"}
        for name, bundle in bundles.items()
        if name != "attention_probs" and not bundle.static
        for record in bundle.records
    )


def test_hidden_states_match_forward_exactly_and_embedding_toggle() -> None:
    model = _model()
    config = _config()
    config.targets.selected = ["hidden_states"]
    input_ids = torch.tensor([[1, 2, 3, 4]])
    with torch.inference_mode():
        reference = model(
            input_ids=input_ids,
            output_hidden_states=True,
            return_dict=True,
        ).hidden_states

    included = capture_targets(model, input_ids, config)["hidden_states"]
    assert [record.layer for record in included.records] == [0, 1, 2]
    for record, expected in zip(included.records, reference, strict=True):
        torch.testing.assert_close(record.matrix, expected[0], rtol=0, atol=0)

    config.targets.hidden_states.include_embeddings = False
    excluded = capture_targets(model, input_ids, config)["hidden_states"]
    assert [record.layer for record in excluded.records] == [1, 2]
    for record, expected in zip(excluded.records, reference[1:], strict=True):
        torch.testing.assert_close(record.matrix, expected[0], rtol=0, atol=0)


def test_query_and_mlp_hooks_match_projection_recomputation() -> None:
    model = _model()
    config = _config()
    config.targets.selected = ["queries.Q", "mlp_activations"]
    config.targets.queries.rope = "post"
    config.targets.mlp_activations.point = "down_proj_in"
    input_ids = torch.tensor([[1, 2, 3, 4]])
    layer = model.model.layers[0]
    captured_inputs: dict[str, Any] = {}

    def attention_input(
        module: torch.nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        captured_inputs["attention"] = (args, kwargs)

    def mlp_input(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
        captured_inputs["mlp"] = args[0]

    attention_handle = layer.self_attn.register_forward_pre_hook(attention_input, with_kwargs=True)
    mlp_handle = layer.mlp.register_forward_pre_hook(mlp_input)
    with torch.inference_mode():
        model(input_ids=input_ids)
    attention_handle.remove()
    mlp_handle.remove()

    bundles = capture_targets(model, input_ids, config)
    args, kwargs = captured_inputs["attention"]
    hidden = kwargs.get("hidden_states", args[0] if args else None)
    with torch.inference_mode():
        query = layer.self_attn.q_proj(hidden).view(1, 4, 4, 4).transpose(1, 2)
        query, _ = apply_rotary_pos_emb(
            query,
            query,
            *kwargs["position_embeddings"],
        )
    for head in range(4):
        torch.testing.assert_close(
            bundles["queries.Q"].records[head].matrix,
            query[0, head],
            rtol=0,
            atol=0,
        )
    mlp_hidden = captured_inputs["mlp"]
    with torch.inference_mode():
        expected_mlp = layer.mlp.act_fn(layer.mlp.gate_proj(mlp_hidden)) * layer.mlp.up_proj(
            mlp_hidden
        )
    torch.testing.assert_close(
        bundles["mlp_activations"].records[0].matrix,
        expected_mlp[0],
        rtol=0,
        atol=0,
    )
    assert bundles["queries.Q"].records[0].flags["hook_point"] == "self_attn.post_rope"
    # The tiny model has no query normalization.
    assert bundles["queries.Q"].records[0].flags["qk_norm_applied"] is None
    assert bundles["mlp_activations"].records[0].flags["hook_point"] == "down_proj_in"


def test_attention_probabilities_guard_causality_and_truncated_svd() -> None:
    model = _model()
    config = _config()
    config.targets.selected = ["attention_probs"]
    config.data.sequence_lengths = [6]
    config.targets.attention_probs.max_sequence_length = 6
    config.targets.attention_probs.top_k = 2
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])

    bundle = capture_targets(model, input_ids, config)["attention_probs"]
    assert bundle.meta["kernel_forced"] is True
    for record in bundle.records:
        torch.testing.assert_close(record.matrix.sum(dim=-1), torch.ones(6), rtol=0, atol=1e-6)
        assert torch.count_nonzero(torch.triu(record.matrix, diagonal=1)) == 0

    approximate = randomized_singular_values(bundle.records[0].matrix, 2, seed=config.seed)
    exact = torch.linalg.svdvals(bundle.records[0].matrix)[:2]
    torch.testing.assert_close(approximate, exact, rtol=1e-5, atol=1e-6)
    analysis = analyze_targets({"attention_probs": bundle}, config)
    target = analysis["targets"]["attention_probs"]
    unit = target["layers"][0]["units"][0]
    assert unit["spectrum"] == "truncated@2"
    # Row/column statistics are exact even though the spectrum is randomized.
    assert unit["row_norm_stats"] is not None
    assert unit["col_norm_stats"] is not None
    layer, head = target["layers"][0]["layer"], unit["unit"]
    assert unit["svd"]["seed"] == config.seed + 1_000_003 * layer + (head or 0)
    assert unit["svd"]["top_k"] == 2
    assert unit["svd"]["oversampling"] == config.targets.attention_probs.oversampling
    assert unit["svd"]["power_iterations"] == config.targets.attention_probs.power_iterations
    # Provenance is recorded per matrix, not averaged into the summaries.
    assert not any(path.startswith("svd.") for path in target["model_summary"])

    config.data.sequence_lengths = [7]
    with pytest.raises(UnsupportedTargetError, match="exceeds max_sequence_length"):
        default_registry.validate(config.targets.selected, model, config)
    config.data.sequence_lengths = [6]
    with pytest.raises(CaptureError, match="exceeds max_sequence_length"):
        capture_targets(model, torch.ones((1, 7), dtype=torch.long), config)


def test_weight_capture_is_exact_reversible_and_never_forwards() -> None:
    model = _model(kv_heads=2)
    config = _config()
    config.targets.selected = ["weights.q_proj", "weights.o_proj", "weights.up_proj"]
    calls = 0

    def count_forward(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
        nonlocal calls
        calls += 1

    handle = model.register_forward_pre_hook(count_forward)
    bundles = capture_targets(model, None, config)
    handle.remove()
    assert calls == 0

    layer = model.model.layers[0]
    q_records = [record.matrix for record in bundles["weights.q_proj"].records if record.layer == 0]
    o_records = [record.matrix for record in bundles["weights.o_proj"].records if record.layer == 0]
    torch.testing.assert_close(
        torch.cat(q_records, dim=0), layer.self_attn.q_proj.weight.float(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        torch.cat(o_records, dim=1), layer.self_attn.o_proj.weight.float(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        bundles["weights.up_proj"].records[0].matrix,
        layer.mlp.up_proj.weight.float(),
        rtol=0,
        atol=0,
    )
    assert all(
        record.axes == {"rows": "out_dim", "cols": "in_dim"}
        for record in bundles["weights.q_proj"].records
    )


def test_kv_hidden_and_queries_share_one_forward() -> None:
    model = _model()
    config = _config()
    config.targets.selected = ["kv_cache.K", "kv_cache.V", "hidden_states", "queries.Q"]
    calls = 0

    def count_forward(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
        nonlocal calls
        calls += 1

    handle = model.register_forward_pre_hook(count_forward)
    bundles = capture_targets(model, torch.tensor([[1, 2, 3, 4]]), config)
    handle.remove()
    assert calls == 1
    assert set(bundles) == set(config.targets.selected)


def test_weights_only_cli_skips_data_and_forward(tmp_path, monkeypatch) -> None:
    model = _model()
    config = _config()
    config.run_name = "weights-only"
    config.output.dir = tmp_path
    config.output.save_sidecar_npz = False
    config.targets.selected = ["weights.q_proj"]
    calls = 0

    def count_forward(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
        nonlocal calls
        calls += 1

    handle = model.register_forward_pre_hook(count_forward)
    monkeypatch.setattr(pipeline_run, "load_model_and_tokenizer", lambda _config: (model, object()))

    def forbidden(*_args, **_kwargs):
        raise AssertionError("weights-only runs must not load benchmark data")

    monkeypatch.setattr(pipeline_run, "load_benchmark_samples", forbidden)
    outcome = pipeline_run.run_pipeline(config)
    handle.remove()
    document = read(outcome.output_path)
    assert calls == 0
    assert document["samples"] == []
    assert set(document["model_level"]["targets"]) == {"weights.q_proj"}


def test_attention_length_is_reported_as_unsupported_in_dry_run(monkeypatch) -> None:
    config = _config()
    config.targets.selected = ["attention_probs"]
    config.targets.attention_probs.max_sequence_length = 8
    config.data.sequence_lengths = [9]
    monkeypatch.setattr(
        pipeline_run, "load_model_and_tokenizer", lambda _config: (_model(), object())
    )
    plan = pipeline_run.dry_run_plan(config)
    assert plan["all_targets_supported"] is False
    assert plan["target_support"]["attention_probs"]["supported"] is False
    assert "exceeds max_sequence_length" in plan["target_support"]["attention_probs"]["reason"]


def test_cli_mixed_activation_and_static_targets_is_reproducible(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_HOME", "/tmp/tensor_spectra-hf")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    common = [
        "--output.dir",
        str(tmp_path),
        "--output.save_sidecar_npz",
        "false",
        "--targets.selected",
        "[kv_cache.K, hidden_states, weights.q_proj]",
        "--data.sequence_lengths",
        "[4]",
        "--data.n_samples",
        "1",
    ]
    assert runner.main(["run", "--config", str(CONFIG_PATH), *common, "--run_name", "mixed-a"]) == 0
    assert runner.main(["run", "--config", str(CONFIG_PATH), *common, "--run_name", "mixed-b"]) == 0
    first = read(tmp_path / "mixed-a" / "result.json")
    second = read(tmp_path / "mixed-b" / "result.json")
    assert set(first["model_level"]["targets"]) == {"weights.q_proj"}
    assert set(first["samples"][0]["targets"]) == {"kv_cache.K", "hidden_states"}
    assert first["model_level"] == second["model_level"]
    assert first["samples"] == second["samples"]


def _accelerator() -> str | None:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return None


@pytest.mark.skipif(_accelerator() is None, reason="needs a CUDA or MPS device")
def test_attention_probabilities_leave_the_accelerator_layer_by_layer() -> None:
    device = _accelerator()
    model = _model().to(device)
    config = _config()
    config.targets.selected = ["attention_probs"]
    config.data.sequence_lengths = [6]
    config.targets.attention_probs.max_sequence_length = 6
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], device=device)
    plugin = default_registry.resolve("attention_probs")
    names = ("attention_probs",)
    with torch.inference_mode(), plugin.capture_context(model, names, config) as state:
        output = model(input_ids=input_ids, **plugin.forward_kwargs(names, config))
    # The model output carries the CPU copies: no layer's probabilities stay on the device.
    assert all(tensor.device.type == "cpu" for tensor in output.attentions)
    assert all(a is b for a, b in zip(output.attentions, state["attentions"], strict=True))

    bundle = capture_targets(model, input_ids, config)["attention_probs"]
    reference = _model().eval()
    reference.config._attn_implementation = "eager"
    with torch.inference_mode():
        expected = reference(input_ids=input_ids.cpu(), output_attentions=True).attentions
    for record in bundle.records:
        torch.testing.assert_close(
            record.matrix, expected[record.layer][0, record.unit], rtol=1e-4, atol=1e-5
        )


def test_attention_probabilities_report_the_runtime_dtype_of_a_bfloat16_model() -> None:
    model = _model().to(torch.bfloat16)
    config = _config()
    config.targets.selected = ["attention_probs"]
    config.data.sequence_lengths = [6]
    config.targets.attention_probs.max_sequence_length = 6
    bundle = capture_targets(model, torch.tensor([[1, 2, 3, 4, 5, 6]]), config)["attention_probs"]
    # Converted to float32 layer by layer in the hook, yet labelled with the model's dtype.
    assert bundle.meta["runtime_dtype"] == "bfloat16"
    assert all(record.matrix.dtype == torch.float32 for record in bundle.records)
    for record in bundle.records:
        torch.testing.assert_close(record.matrix.sum(dim=-1), torch.ones(6), rtol=0, atol=2e-2)


def _normed_model(family: str) -> PreTrainedModel:
    """Tiny model of a family whose attention adds a bias or a Q/K normalization to Llama."""
    from transformers import (
        CohereConfig,
        CohereForCausalLM,
        Olmo2Config,
        Olmo2ForCausalLM,
        PhiConfig,
        PhiForCausalLM,
        Qwen2Config,
        Qwen2ForCausalLM,
        Qwen3Config,
        Qwen3ForCausalLM,
    )

    classes = {
        "llama": (LlamaConfig, LlamaForCausalLM),
        "qwen2": (Qwen2Config, Qwen2ForCausalLM),  # k_proj bias
        "qwen3": (Qwen3Config, Qwen3ForCausalLM),  # per-head q_norm/k_norm
        "olmo2": (Olmo2Config, Olmo2ForCausalLM),  # q_norm/k_norm over the whole projection
        "cohere": (CohereConfig, CohereForCausalLM),  # interleaved RoPE, per-head layer norms
        "phi": (PhiConfig, PhiForCausalLM),  # rotary on part of the head, q/k_layernorm
    }
    extra = {
        "cohere": {"use_qk_norm": True},
        "phi": {"partial_rotary_factor": 0.5, "qk_layernorm": True},
    }.get(family, {})
    config_class, model_class = classes[family]
    torch.manual_seed(13)
    model = model_class(
        config_class(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            eos_token_id=0,
            attn_implementation="eager",
            **extra,
        )
    ).eval()
    # Biases start at zero and norm gains at one: randomize them so they matter.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("bias") or "norm" in name:
                parameter.normal_()
    return model


@pytest.mark.parametrize("family", ["llama", "qwen2", "qwen3", "olmo2", "cohere", "phi"])
def test_kv_hooks_reproduce_the_cached_keys_and_values(family: str) -> None:
    model = _normed_model(family)
    config = _config()
    config.targets.selected = ["kv_cache.K", "kv_cache.V"]
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    cached = capture_targets(model, input_ids, config)
    config.targets.kv_cache.source = "hooks"
    hooked = capture_targets(model, input_ids, config)

    for target in ("kv_cache.K", "kv_cache.V"):
        assert len(hooked[target].records) == len(cached[target].records) == 4
        for expected, actual in zip(cached[target].records, hooked[target].records, strict=True):
            torch.testing.assert_close(actual.matrix, expected.matrix)
            assert actual.flags["hook_point"] == "self_attn.post_rope"


def _normalized_projection(model: PreTrainedModel, kind: str, input_ids: torch.Tensor) -> Any:
    """Output of layer 0's ``{kind}_norm`` as ``[heads, tokens, d_head]``."""
    norm = getattr(model.model.layers[0].self_attn, f"{kind}_norm")
    captured: list[torch.Tensor] = []
    handle = norm.register_forward_hook(lambda module, args, output: captured.append(output))
    with torch.inference_mode():
        model(input_ids=input_ids)
    handle.remove()
    return captured[0].reshape(input_ids.shape[-1], -1, 4).transpose(0, 1)


@pytest.mark.parametrize("family", ["qwen3", "olmo2"])
def test_pre_rope_hooks_apply_or_skip_the_projection_norm(family: str) -> None:
    model = _normed_model(family)
    config = _config()
    config.targets.selected = ["kv_cache.K", "queries.Q"]
    config.targets.kv_cache.source = "hooks"
    config.targets.kv_cache.rope = "pre"
    config.targets.queries.rope = "pre"
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    applied = capture_targets(model, input_ids, config)

    for target, kind in (("kv_cache.K", "k"), ("queries.Q", "q")):
        expected = _normalized_projection(model, kind, input_ids)
        layer_zero = [record for record in applied[target].records if record.layer == 0]
        for record in layer_zero:
            torch.testing.assert_close(record.matrix, expected[record.unit])
            assert record.flags["hook_point"] == "self_attn.pre_rope"
            assert record.flags["qk_norm_applied"] is True

    config.targets.kv_cache.qk_norm = "skip"
    config.targets.queries.qk_norm = "skip"
    skipped = capture_targets(model, input_ids, config)
    attention = model.model.layers[0].self_attn
    inputs: list[torch.Tensor] = []
    handle = attention.register_forward_pre_hook(
        lambda module, args, kwargs: inputs.append(
            kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        ),
        with_kwargs=True,
    )
    with torch.inference_mode():
        model(input_ids=input_ids)
    handle.remove()
    for target, kind, heads in (("kv_cache.K", "k", 2), ("queries.Q", "q", 4)):
        with torch.inference_mode():
            projected = getattr(attention, f"{kind}_proj")(inputs[0][0])
        raw = projected.view(6, heads, 4).transpose(0, 1)
        for record in [item for item in skipped[target].records if item.layer == 0]:
            torch.testing.assert_close(record.matrix, raw[record.unit])
            assert record.flags["hook_point"] == "self_attn.pre_rope"
            assert record.flags["qk_norm_applied"] is False
            assert not torch.allclose(record.matrix, applied[target].records[record.unit].matrix)


@pytest.mark.parametrize(
    ("names", "norm"),
    [
        (("weird_norm",), torch.nn.LayerNorm(4)),  # unrecognized normalization
        (("q_norm", "k_norm"), torch.nn.LayerNorm(4, elementwise_affine=False)),  # scope unknown
    ],
)
def test_hooks_refuse_projection_norms_they_cannot_reproduce(
    names: tuple[str, ...], norm: torch.nn.Module
) -> None:
    model = _model()
    for layer in model.model.layers:
        for name in names:
            setattr(layer.self_attn, name, norm)
    config = _config()
    config.targets.kv_cache.source = "hooks"
    with pytest.raises(UnsupportedTargetError):
        default_registry.validate(("kv_cache.K",), model, config)
    with pytest.raises(UnsupportedTargetError):
        default_registry.validate(("queries.Q",), model, config)


def test_hooks_refuse_an_unrecognized_rotation_only_when_they_need_it(monkeypatch) -> None:
    import transformers.models.llama.modeling_llama as modeling

    def unrecognized(first, second, third, fourth):  # pragma: no cover - never called
        raise AssertionError

    monkeypatch.setattr(modeling, "apply_rotary_pos_emb", unrecognized)
    model = _model()
    config = _config()
    config.targets.selected = ["kv_cache.K", "queries.Q"]
    config.targets.kv_cache.source = "hooks"
    config.targets.kv_cache.rope = "pre"
    config.targets.queries.rope = "pre"
    default_registry.validate(("kv_cache.K", "queries.Q"), model, config)
    config.approximation.attention_aware.key_space = "pre"
    config.approximation.attention_aware.enabled = True
    for target in ("kv_cache.K", "queries.Q"):
        with pytest.raises(UnsupportedTargetError, match="signature"):
            default_registry.validate((target,), model, config)


def test_kv_and_query_bundles_carry_their_projection_biases() -> None:
    model = _normed_model("qwen2")
    config = _config()
    config.targets.selected = ["kv_cache.K", "kv_cache.V", "queries.Q"]
    config.targets.kv_cache.source = "hooks"
    config.targets.kv_cache.rope = "pre"
    bundles = capture_targets(model, torch.tensor([[1, 2, 3, 4, 5, 6]]), config)
    attention = model.model.layers[1].self_attn

    for target, projection, heads in (
        ("kv_cache.K", attention.k_proj, 2),
        ("kv_cache.V", attention.v_proj, 2),
        ("queries.Q", attention.q_proj, 4),
    ):
        offsets = bundles[target].offsets
        assert offsets is not None and len(offsets) == 2 * heads
        expected = projection.bias.detach().view(heads, 4)
        for head in range(heads):
            torch.testing.assert_close(offsets[(1, head)], expected[head])

    # Qwen3 has no projection bias; Llama neither.
    assert (
        capture_targets(_normed_model("qwen3"), torch.tensor([[1, 2, 3]]), config)[
            "kv_cache.K"
        ].offsets
        is None
    )


@pytest.mark.parametrize("family", ["llama", "qwen3", "cohere", "phi"])
def test_stored_rotations_map_pre_rope_captures_to_post_rope(family: str) -> None:
    model = _normed_model(family)
    config = _config()
    config.targets.selected = ["kv_cache.K", "queries.Q"]
    config.targets.kv_cache.source = "hooks"
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    post = capture_targets(model, input_ids, config)
    assert post["kv_cache.K"].rotations is None and post["queries.Q"].rotations is None
    config.targets.kv_cache.rope = "pre"
    config.targets.queries.rope = "pre"
    pre = capture_targets(model, input_ids, config)

    for target in ("kv_cache.K", "queries.Q"):
        rotations = pre[target].rotations
        assert rotations is not None and set(rotations) == {0, 1}
        for before, after in zip(pre[target].records, post[target].records, strict=True):
            rotated = rotations[before.layer](before.matrix.double())
            assert rotated.dtype == torch.float64
            torch.testing.assert_close(rotated.float(), after.matrix, rtol=1e-5, atol=1e-5)
    assert capture_targets(model, input_ids, config)["kv_cache.K"].rotations is not None


@pytest.mark.skipif(_accelerator() is None, reason="needs a CUDA or MPS device")
def test_rotations_captured_on_an_accelerator_apply_to_float64_cpu_matrices() -> None:
    # Pre-RoPE attention-aware approximation rotates float64 CPU keys with angles captured on
    # the model's device; MPS cannot cast to float64 before leaving the device.
    device = _accelerator()
    model = _normed_model("llama").to(device)
    config = _config()
    config.targets.selected = ["kv_cache.K"]
    config.targets.kv_cache.source = "hooks"
    config.targets.kv_cache.rope = "pre"
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], device=device)
    bundle = capture_targets(model, input_ids, config)["kv_cache.K"]
    assert bundle.rotations is not None
    record = bundle.records[0]
    on_cpu = record.matrix.detach().cpu().double()
    rotated = bundle.rotations[record.layer](on_cpu)
    assert rotated.device.type == "cpu" and rotated.dtype == torch.float64
    torch.testing.assert_close(
        rotated.float(), bundle.rotations[record.layer](record.matrix).cpu(), rtol=1e-5, atol=1e-5
    )


@pytest.mark.parametrize("compose", ["unit", "layer"])
def test_rope_comparison_rotates_the_pre_rope_capture_in_one_run(compose: str) -> None:
    model = _model()
    config = load_config(
        CONFIG_PATH,
        overrides=[
            "--targets.selected",
            "[kv_cache.K, queries.Q]",
            "--targets.kv_cache.source",
            "hooks",
            "--targets.kv_cache.rope",
            "pre",
            "--targets.queries.rope",
            "pre",
            "--analysis.rope_comparison",
            "true",
            "--analysis.compose",
            compose,
            "--approximation.enabled",
            "false",
        ],
    )
    input_ids = torch.tensor([[3, 9, 14, 27, 31, 40, 52, 60]])
    bundles = capture_targets(model, input_ids, config)
    assert bundles["kv_cache.K"].rotations is not None
    result = analyze_targets(bundles, config)

    # Reference: the post-RoPE capture the model attends with, analyzed the same way.
    config.targets.kv_cache.rope = "post"
    config.targets.queries.rope = "post"
    config.analysis.rope_comparison = False
    post = analyze_targets(capture_targets(model, input_ids, config), config)
    for target in ("kv_cache.K", "queries.Q"):
        comparison = result["targets"][target]["rope_comparison"]
        assert comparison["enabled"] is True
        expected = post["targets"][target]["layers"]
        records = comparison["records"]
        units = [unit for layer in expected for unit in layer["units"]]
        assert len(records) == len(units)
        for record, unit in zip(records, units, strict=True):
            assert record["post"]["norms"]["spectral"] == pytest.approx(
                unit["norms"]["spectral"], rel=1e-5
            )
            assert record["post"]["rank"]["stable"] == pytest.approx(
                unit["rank"]["stable"], rel=1e-4
            )
            # RoPE rotates each token row: the Frobenius norm is unchanged.
            assert record["post"]["norms"]["frobenius"] == pytest.approx(
                record["pre"]["norms"]["frobenius"], rel=1e-5
            )
        assert any(record["spectrum_relative_change"] > 1e-3 for record in records)
        summary = comparison["summary"]
        assert summary["pre"]["norms.spectral"] > 0 and summary["post"]["rank.stable"] > 0
        assert ("composition" in comparison) is (compose != "unit")


def test_rope_comparison_needs_a_pre_rope_capture() -> None:
    with pytest.raises(ConfigError, match="rope_comparison rotates pre-RoPE captures"):
        load_config(CONFIG_PATH, overrides=["--analysis.rope_comparison", "true"])


@pytest.mark.parametrize("per_head", [True, False])
def test_weight_bias_diagnostics_follow_the_projection_bias(per_head: bool) -> None:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from tensor_spectra.analysis import run

    torch.manual_seed(3)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
            eos_token_id=0,
        )
    ).eval()
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.k_proj.bias.normal_(std=2.0)
    config = load_config(CONFIG_PATH)
    config.targets.selected = ["weights.k_proj", "weights.o_proj"]
    config.targets.weights.per_head_split = per_head
    config.analysis.offset.enabled = True
    config.cross_layer.enabled = False
    bundles = capture_targets(model, torch.tensor([[1, 2, 3, 4]]), config)
    biases = bundles["weights.k_proj"].output_biases
    assert biases is not None and len(biases) == len(bundles["weights.k_proj"].records)
    assert bundles["weights.o_proj"].output_biases is None  # Qwen2 o_proj has no bias

    targets = run(bundles, config)["targets"]
    for layer in targets["weights.k_proj"]["layers"]:
        attention = model.model.layers[layer["layer"]].self_attn
        for unit in layer["units"]:
            index = unit["unit"]
            weight = attention.k_proj.weight.detach().double()
            bias = attention.k_proj.bias.detach().double()
            if index is not None:
                weight, bias = weight[4 * index : 4 * index + 4], bias[4 * index : 4 * index + 4]
            left, singular_values, _ = torch.linalg.svd(weight, full_matrices=False)
            block = unit["offset"]["bias"]
            assert block["norm"] == pytest.approx(float(bias.norm()), rel=1e-6)
            assert block["to_sigma1"] == pytest.approx(
                float(bias.norm() / singular_values[0]), rel=1e-6
            )
            assert block["to_frobenius"] == pytest.approx(
                float(bias.norm() / weight.norm()), rel=1e-6
            )
            cosine = abs(float(left[:, 0] @ bias)) / float(bias.norm())
            assert block["cos_u1"] == pytest.approx(cosine, rel=1e-5, abs=1e-6)
    o_unit = targets["weights.o_proj"]["layers"][0]["units"][0]
    assert o_unit["offset"]["bias"] is None and "bias_reason" in o_unit["offset"]
    assert "offset.bias.norm" in targets["weights.k_proj"]["model_summary"]
