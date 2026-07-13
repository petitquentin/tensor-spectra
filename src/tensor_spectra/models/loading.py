"""Pinned Hugging Face model and tokenizer loading."""

from __future__ import annotations

from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)
from transformers import (
    __version__ as transformers_version,
)

from tensor_spectra.config import ModelConfig, TensorSpectraConfig
from tensor_spectra.repro import set_global_seed

_DTYPES: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


class ModelLoadError(RuntimeError):
    """Raised when a pinned model/tokenizer pair cannot be loaded."""


def _split_config(config: TensorSpectraConfig | ModelConfig) -> tuple[ModelConfig, int | None]:
    if isinstance(config, TensorSpectraConfig):
        return config.model, config.seed
    return config, None


def _device_loading_arguments(
    device_map: str | dict[str, int | str],
) -> tuple[dict[str, Any], str | None]:
    if isinstance(device_map, str) and device_map in {"cpu", "cuda", "mps"}:
        return {}, device_map
    return {"device_map": device_map}, None


def _dtype_loading_argument(dtype: torch.dtype) -> dict[str, torch.dtype]:
    # Transformers 5 renamed the long-standing torch_dtype keyword to dtype.
    major_version = int(transformers_version.split(".", maxsplit=1)[0])
    return {"dtype" if major_version >= 5 else "torch_dtype": dtype}


def load_model_and_tokenizer(
    config: TensorSpectraConfig | ModelConfig,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Load a causal LM and tokenizer from the exact configured revision.

    The model is returned in evaluation mode. Both artifacts receive the same
    immutable commit revision and ``trust_remote_code`` policy.
    """
    force_eager_attention = (
        isinstance(config, TensorSpectraConfig) and "attention_probs" in config.targets.selected
    )
    model_config, seed = _split_config(config)
    if seed is not None:
        set_global_seed(seed)

    load_arguments, target_device = _device_loading_arguments(model_config.device_map)
    common_arguments = {
        "revision": model_config.revision,
        "trust_remote_code": model_config.trust_remote_code,
    }
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            model_config.hf_id,
            **common_arguments,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_config.hf_id,
            attn_implementation=(
                "eager" if force_eager_attention else model_config.attn_implementation
            ),
            **common_arguments,
            **_dtype_loading_argument(_DTYPES[model_config.dtype]),
            **load_arguments,
        )
        if target_device is not None:
            if target_device == "cuda" and not torch.cuda.is_available():
                raise ModelLoadError("model.device_map='cuda' requested but CUDA is unavailable")
            if target_device == "mps" and not torch.backends.mps.is_available():
                raise ModelLoadError("model.device_map='mps' requested but MPS is unavailable")
            model.to(target_device)
        model.eval()
    except ModelLoadError:
        raise
    except Exception as exc:
        raise ModelLoadError(
            f"failed to load '{model_config.hf_id}' at revision '{model_config.revision}': {exc}"
        ) from exc

    if tokenizer is None:
        raise ModelLoadError(f"no tokenizer was returned for '{model_config.hf_id}'")
    return model, tokenizer
