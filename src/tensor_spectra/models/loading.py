"""Pinned Hugging Face model and tokenizer loading."""

from __future__ import annotations

from typing import Any

import torch
from transformers import (
    AutoConfig,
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


class OffloadedModelError(ModelLoadError):
    """Raised when Accelerate offloaded part of a model, leaving weights on the meta device."""


def reject_offloaded(model: torch.nn.Module) -> None:
    """Raise :class:`OffloadedModelError` if any parameter of ``model`` is on the meta device.

    With ``device_map: auto``, Accelerate offloads what does not fit on the accelerators to CPU
    RAM or disk and replaces those weights by meta tensors, loaded only during the forward.
    Weight targets, whitening and attention-aware analysis read the weights directly, so such
    a model cannot be analyzed.
    """
    offloaded = [name for name, parameter in model.named_parameters() if parameter.is_meta]
    if not offloaded:
        return
    device_map = getattr(model, "hf_device_map", None) or {}
    placements = [
        f"{module} -> {device}"
        for module, device in device_map.items()
        if any(not module or name.startswith(f"{module}.") for name in offloaded)
    ]
    shown = placements or offloaded
    where = ", ".join(shown[:4]) + (f", ... ({len(shown)} in total)" if len(shown) > 4 else "")
    name = getattr(getattr(model, "config", None), "name_or_path", None) or type(model).__name__
    raise OffloadedModelError(
        f"'{name}' does not fit on the selected devices: Accelerate offloaded part of it "
        f"({where}), leaving {len(offloaded)} parameters on the meta device, which TensorSpectra "
        "cannot read. Set model.device_map to a single device that holds the whole model "
        "(cuda, mps or cpu), use a smaller model.dtype (bfloat16 or float16), or use a smaller "
        "model or a larger GPU."
    )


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
    reject_offloaded(model)
    return model, tokenizer


def load_model_skeleton(config: TensorSpectraConfig | ModelConfig) -> PreTrainedModel:
    """Build the pinned model's module structure on the meta device, without its weights.

    Only the configuration file is fetched. The skeleton answers structural questions
    (architecture description, target support) before committing to a full load.
    """
    from accelerate import init_empty_weights

    model_config, _ = _split_config(config)
    try:
        architecture = AutoConfig.from_pretrained(
            model_config.hf_id,
            revision=model_config.revision,
            trust_remote_code=model_config.trust_remote_code,
        )
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(
                architecture, trust_remote_code=model_config.trust_remote_code
            )
    except Exception as exc:
        raise ModelLoadError(
            f"failed to build the structure of '{model_config.hf_id}' at revision "
            f"'{model_config.revision}': {exc}"
        ) from exc
    return model.eval()
