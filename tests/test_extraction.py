from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedModel
from transformers.utils import ModelOutput

from tensor_spectra.config import TensorSpectraConfig, load_config
from tensor_spectra.extraction import (
    ArchitectureSupport,
    MatrixRecord,
    RecordValidationError,
    SupportStatus,
    TargetBundle,
    TargetPlugin,
    TargetRegistry,
    UnknownTargetError,
    UnsupportedTargetError,
    capture_targets,
    default_registry,
)
from tensor_spectra.models import describe, load_model_and_tokenizer

CONFIG_PATH = Path(__file__).parent / "configs" / "tiny.yaml"


def _record(matrix: torch.Tensor | None = None) -> MatrixRecord:
    return MatrixRecord(
        target="synthetic",
        layer=0,
        unit=0,
        matrix=torch.ones((3, 2), dtype=torch.float32) if matrix is None else matrix,
        axes={"rows": "tokens", "cols": "channels"},
        flags={"rope_applied": None, "hook_point": None},
    )


def test_matrix_record_and_bundle_preserve_axis_semantics() -> None:
    record = _record()
    bundle = TargetBundle(
        target="synthetic",
        static=False,
        records=[record],
        meta={
            "n_layers": 1,
            "n_units": 1,
            "R": 3,
            "C": 2,
            "runtime_dtype": "float16",
            "kernel_forced": False,
        },
    )

    assert record.axes == {"rows": "tokens", "cols": "channels"}
    assert bundle.records == [record]
    assert bundle.meta["R"] == 3


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        (torch.ones((3, 2), dtype=torch.float64), "float32"),
        (torch.tensor([[float("nan")]], dtype=torch.float32), "NaN or Inf"),
        (torch.ones(3, dtype=torch.float32), "two-dimensional"),
    ],
)
def test_matrix_record_rejects_invalid_analysis_matrices(
    matrix: torch.Tensor, message: str
) -> None:
    with pytest.raises(RecordValidationError, match=message):
        _record(matrix)


class UnsupportedPlugin(TargetPlugin):
    names = ("unsupported.target",)
    architecture_support = ArchitectureSupport.PER_FAMILY

    def support(self, model: PreTrainedModel, config: TensorSpectraConfig) -> SupportStatus:
        return SupportStatus(False, self.architecture_support, "architecture family is unsupported")

    def extract(
        self,
        output: ModelOutput,
        state: Any,
        model: PreTrainedModel,
        input_ids: torch.Tensor,
        selected_names: tuple[str, ...],
        config: TensorSpectraConfig,
    ) -> dict[str, TargetBundle]:
        return {}


def test_registry_resolves_kv_and_rejects_unknown_or_unsupported_targets() -> None:
    config = load_config(CONFIG_PATH)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
        )
    )

    assert default_registry.resolve("kv_cache.K") is default_registry.resolve("kv_cache.V")
    with pytest.raises(UnknownTargetError, match="unknown target"):
        default_registry.resolve("not.registered")

    registry = TargetRegistry()
    registry.register(UnsupportedPlugin())
    with pytest.raises(UnsupportedTargetError, match="architecture family is unsupported"):
        registry.validate(("unsupported.target",), model, config)

    config.targets.kv_cache.source = "hooks"
    hook_support = default_registry.validate(("kv_cache.K",), model, config)
    assert hook_support["kv_cache.K"].supported is True
    assert hook_support["kv_cache.K"].level is ArchitectureSupport.PER_FAMILY


def test_tiny_model_kv_capture_shapes_semantics_and_determinism() -> None:
    config = load_config(CONFIG_PATH)
    model, _ = load_model_and_tokenizer(config)
    metadata = describe(model)
    input_ids = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
    forward_calls = 0

    def count_forward(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
        nonlocal forward_calls
        forward_calls += 1

    handle = model.register_forward_pre_hook(count_forward)
    first = capture_targets(model, input_ids, config)
    handle.remove()
    second = capture_targets(model, input_ids, config)

    assert forward_calls == 1
    assert set(first) == {"kv_cache.K", "kv_cache.V"}
    for target, bundle in first.items():
        assert len(bundle.records) == metadata["n_layers"] * metadata["n_kv_heads"]
        assert bundle.meta == {
            "n_layers": metadata["n_layers"],
            "n_units": metadata["n_kv_heads"],
            "R": input_ids.shape[-1],
            "C": metadata["d_head"],
            "runtime_dtype": "float32",
            "kernel_forced": False,
        }
        for record, repeated_record in zip(bundle.records, second[target].records, strict=True):
            assert record.matrix.shape == (input_ids.shape[-1], metadata["d_head"])
            assert record.matrix.dtype == torch.float32
            assert record.axes == {"rows": "tokens", "cols": "channels"}
            assert torch.isfinite(record.matrix).all()
            torch.testing.assert_close(record.matrix, repeated_record.matrix, rtol=0, atol=0)

    assert all(record.flags["rope_applied"] is True for record in first["kv_cache.K"].records)
    assert all(record.flags["rope_applied"] is False for record in first["kv_cache.V"].records)
    for key, value in zip(first["kv_cache.K"].records, first["kv_cache.V"].records, strict=True):
        assert (key.layer, key.unit, key.matrix.shape) == (
            value.layer,
            value.unit,
            value.matrix.shape,
        )


def test_gqa_capture_uses_distinct_kv_heads_and_expands_exact_groups() -> None:
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=4,
        )
    ).eval()
    metadata = describe(model)
    input_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    config = load_config(CONFIG_PATH)
    config.targets.selected = ["kv_cache.K"]

    distinct = capture_targets(model, input_ids, config)["kv_cache.K"]
    config.targets.kv_cache.expand_gqa = True
    expanded = capture_targets(model, input_ids, config)["kv_cache.K"]

    assert metadata["n_kv_heads"] == 2
    assert metadata["n_heads"] == 4
    assert distinct.meta["n_units"] == metadata["n_kv_heads"]
    assert expanded.meta["n_units"] == metadata["n_heads"]
    assert len(distinct.records) == 2
    assert len(expanded.records) == 4
    for expanded_unit, source_unit in enumerate((0, 0, 1, 1)):
        torch.testing.assert_close(
            expanded.records[expanded_unit].matrix,
            distinct.records[source_unit].matrix,
            rtol=0,
            atol=0,
        )
