from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from tensor_spectra.config import ModelConfig, load_config
from tensor_spectra.models import (
    ModelIntrospectionError,
    OffloadedModelError,
    describe,
    first_model_device,
    load_model_and_tokenizer,
    reject_offloaded,
)

CONFIG_PATH = Path(__file__).parent / "configs" / "tiny.yaml"


class FakeModel(nn.Module):
    def __init__(self, config: object) -> None:
        super().__init__()
        self.config = config
        self.weight = nn.Parameter(torch.ones(1))


def test_describe_supports_common_gpt_style_aliases() -> None:
    model = FakeModel(
        SimpleNamespace(
            n_layer=3,
            n_head=4,
            n_embd=32,
            n_inner=None,
            position_embedding_type="absolute",
        )
    )

    assert describe(model) == {
        "n_layers": 3,
        "n_heads": 4,
        "n_kv_heads": 4,
        "d_head": 8,
        "d_ff": 128,
        "hidden_size": 32,
        "rope": False,
        "gqa_factor": 1,
    }


def test_describe_real_tiny_gqa_model() -> None:
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=40,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
    )
    model = LlamaForCausalLM(config)

    metadata = describe(model)

    assert metadata["n_kv_heads"] < metadata["n_heads"]
    assert metadata == {
        "n_layers": 2,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_head": 4,
        "d_ff": 40,
        "hidden_size": 16,
        "rope": True,
        "gqa_factor": 2,
    }


def test_describe_rejects_inconsistent_head_counts() -> None:
    model = FakeModel(
        SimpleNamespace(
            num_hidden_layers=2,
            num_attention_heads=6,
            num_key_value_heads=4,
            hidden_size=24,
            intermediate_size=48,
        )
    )

    with pytest.raises(ModelIntrospectionError, match="not divisible"):
        describe(model)


def test_loader_pins_both_artifacts_and_applies_runtime_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, tuple[str, dict[str, object]]] = {}
    fake_model = FakeModel(SimpleNamespace())
    fake_tokenizer = object()

    def fake_tokenizer_load(hf_id: str, **kwargs: object) -> object:
        calls["tokenizer"] = (hf_id, kwargs)
        return fake_tokenizer

    def fake_model_load(hf_id: str, **kwargs: object) -> FakeModel:
        calls["model"] = (hf_id, kwargs)
        return fake_model

    monkeypatch.setattr(
        "tensor_spectra.models.loading.AutoTokenizer.from_pretrained", fake_tokenizer_load
    )
    monkeypatch.setattr(
        "tensor_spectra.models.loading.AutoModelForCausalLM.from_pretrained", fake_model_load
    )
    config = ModelConfig(
        hf_id="organization/model",
        revision="a" * 40,
        dtype="float32",
        device_map="cpu",
        attn_implementation="eager",
    )

    model, tokenizer = load_model_and_tokenizer(config)

    assert model is fake_model
    assert tokenizer is fake_tokenizer
    assert not model.training
    assert first_model_device(model) == "cpu"
    assert calls["tokenizer"] == (
        "organization/model",
        {"revision": "a" * 40, "trust_remote_code": False},
    )
    assert calls["model"] == (
        "organization/model",
        {
            "revision": "a" * 40,
            "trust_remote_code": False,
            "dtype": torch.float32,
            "attn_implementation": "eager",
        },
    )


def test_loader_forces_eager_when_attention_probabilities_are_selected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, object] = {}
    fake_model = FakeModel(SimpleNamespace())
    monkeypatch.setattr(
        "tensor_spectra.models.loading.AutoTokenizer.from_pretrained",
        lambda *_args, **_kwargs: object(),
    )

    def fake_model_load(*_args: object, **kwargs: object) -> FakeModel:
        calls.update(kwargs)
        return fake_model

    monkeypatch.setattr(
        "tensor_spectra.models.loading.AutoModelForCausalLM.from_pretrained", fake_model_load
    )
    config = load_config(CONFIG_PATH)
    config.model.attn_implementation = "sdpa"
    config.targets.selected = ["attention_probs"]

    load_model_and_tokenizer(config)

    assert calls["attn_implementation"] == "eager"


def test_tiny_pinned_model_tokenizer_introspection_and_determinism() -> None:
    config = load_config(CONFIG_PATH)
    model_a, tokenizer_a = load_model_and_tokenizer(config)
    model_b, tokenizer_b = load_model_and_tokenizer(config)

    metadata = describe(model_a)
    hf_config = model_a.config.get_text_config()
    assert metadata == {
        "n_layers": hf_config.num_hidden_layers,
        "n_heads": hf_config.num_attention_heads,
        "n_kv_heads": hf_config.num_key_value_heads,
        "d_head": hf_config.head_dim,
        "d_ff": hf_config.intermediate_size,
        "hidden_size": hf_config.hidden_size,
        "rope": True,
        "gqa_factor": hf_config.num_attention_heads // hf_config.num_key_value_heads,
    }
    assert not model_a.training
    assert first_model_device(model_a) == "cpu"
    assert next(model_a.parameters()).dtype == torch.float32

    text = "TensorSpectra deterministic tokenizer check"
    tokens_a = tokenizer_a(text, add_special_tokens=True)["input_ids"]
    tokens_b = tokenizer_b(text, add_special_tokens=True)["input_ids"]
    expected_tokens = [1, 323, 6073, 29903, 1103, 336, 11806, 4695, 5993, 3950, 1423]
    assert tokens_a == tokens_b == expected_tokens

    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    with torch.inference_mode():
        logits_a = model_a(input_ids=input_ids).logits
        logits_b = model_b(input_ids=input_ids).logits
    torch.testing.assert_close(logits_a, logits_b, rtol=0, atol=0)


def _disk_offloaded_model(tmp_path: Path) -> LlamaForCausalLM:
    """A tiny model whose second layer Accelerate offloaded to disk (meta weights)."""
    torch.manual_seed(0)
    LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
        )
    ).save_pretrained(tmp_path / "model")
    device_map = {
        "model.embed_tokens": "cpu",
        "model.layers.0": "cpu",
        "model.layers.1": "disk",
        "model.norm": "cpu",
        "model.rotary_emb": "cpu",
        "lm_head": "cpu",
    }
    return AutoModelForCausalLM.from_pretrained(
        tmp_path / "model", device_map=device_map, offload_folder=tmp_path / "offload"
    ).eval()


def test_offloaded_model_is_rejected_at_load_with_what_to_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    offloaded = _disk_offloaded_model(tmp_path)
    monkeypatch.setattr(
        "tensor_spectra.models.loading.AutoTokenizer.from_pretrained", lambda *_a, **_k: object()
    )
    monkeypatch.setattr(
        "tensor_spectra.models.loading.AutoModelForCausalLM.from_pretrained",
        lambda *_a, **_k: offloaded,
    )
    config = ModelConfig(hf_id="organization/model", revision="a" * 40, device_map="auto")

    with pytest.raises(OffloadedModelError) as raised:
        load_model_and_tokenizer(config)
    message = str(raised.value)
    assert "(model.layers.1 -> disk), leaving 9 parameters" in message
    assert "meta device" in message
    assert "Set model.device_map to a single device" in message


def test_offloaded_model_is_rejected_by_capture_even_when_isolating_failures(
    tmp_path: Path,
) -> None:
    from tensor_spectra.extraction import capture_targets

    model = _disk_offloaded_model(tmp_path)
    config = load_config(CONFIG_PATH)
    config.targets.selected = ["kv_cache.K"]
    with pytest.raises(OffloadedModelError, match="Accelerate offloaded"):
        capture_targets(model, torch.tensor([[1, 2, 3]]), config, failures={})


def test_model_on_a_single_device_is_accepted() -> None:
    reject_offloaded(FakeModel(SimpleNamespace()))
