"""Shared command-line implementation for the model-specific KV examples."""

from __future__ import annotations

import argparse
import json
from typing import Any

import torch
from huggingface_hub import HfApi

from tensor_spectra.config import ModelConfig, TargetsConfig, TensorSpectraConfig
from tensor_spectra.extraction import TargetBundle, capture_targets
from tensor_spectra.models import describe, load_model_and_tokenizer


def parse_args(default_model: str, default_prompt: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load a pinned Hugging Face causal LM and inspect its KV cache."
    )
    parser.add_argument("--model", default=default_model, help="Hugging Face model ID")
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional exact commit SHA; omitted means resolve the current main revision",
    )
    parser.add_argument("--prompt", default=default_prompt)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
    )
    parser.add_argument(
        "--device-map",
        default="auto",
        help="Hugging Face device map, such as auto, cuda, or cpu",
    )
    parser.add_argument(
        "--attn-implementation",
        choices=("eager", "sdpa", "flash_attention_2"),
        default="sdpa",
    )
    parser.add_argument(
        "--expand-gqa",
        action="store_true",
        help="Duplicate KV heads across their query-head groups",
    )
    return parser.parse_args()


def resolve_revision(model_id: str, revision: str | None) -> str:
    """Resolve a moving branch name once, then use its immutable commit SHA."""
    if revision is not None:
        return revision
    model_info = HfApi().model_info(model_id, revision="main")
    if model_info.sha is None:
        raise RuntimeError(f"Hugging Face did not return a commit SHA for {model_id}")
    print(f"Resolved {model_id}@main to immutable commit {model_info.sha}")
    print("Reuse it later with: --revision", model_info.sha)
    return model_info.sha


def input_device(model: torch.nn.Module) -> torch.device:
    """Locate the embedding device, including Accelerate-sharded models."""
    embeddings = model.get_input_embeddings()  # type: ignore[attr-defined]
    return embeddings.weight.device


def summarize_bundle(bundle: TargetBundle) -> dict[str, Any]:
    first = bundle.records[0]
    layer_zero = [record for record in bundle.records if record.layer == 0]
    frobenius_norms = torch.tensor(
        [torch.linalg.vector_norm(record.matrix).item() for record in layer_zero]
    )
    return {
        "target": bundle.target,
        "record_count": len(bundle.records),
        "meta": bundle.meta,
        "first_record": {
            "layer": first.layer,
            "unit": first.unit,
            "shape": list(first.matrix.shape),
            "analysis_dtype": str(first.matrix.dtype).removeprefix("torch."),
            "axes": first.axes,
            "flags": first.flags,
            "finite": bool(torch.isfinite(first.matrix).all()),
        },
        "layer_0_frobenius_norm": {
            "min": frobenius_norms.min().item(),
            "mean": frobenius_norms.mean().item(),
            "max": frobenius_norms.max().item(),
        },
    }


def main(default_model: str, default_prompt: str) -> None:
    args = parse_args(default_model, default_prompt)
    if args.max_length <= 0:
        raise SystemExit("--max-length must be positive")
    revision = resolve_revision(args.model, args.revision)

    config = TensorSpectraConfig(
        seed=7,
        run_name="kv-cache-example",
        model=ModelConfig(
            hf_id=args.model,
            revision=revision,
            dtype=args.dtype,
            device_map=args.device_map,
            attn_implementation=args.attn_implementation,
            trust_remote_code=False,
        ),
        targets=TargetsConfig(
            selected=["kv_cache.K", "kv_cache.V"],
            kv_cache={
                "source": "past_key_values",
                "rope": "post",
                "expand_gqa": args.expand_gqa,
            },
        ),
    )

    print(f"Loading {config.model.hf_id} at revision {config.model.revision} ...")
    model, tokenizer = load_model_and_tokenizer(config)
    encoded = tokenizer(
        args.prompt,
        add_special_tokens=True,
        truncation=True,
        max_length=args.max_length,
        return_tensors="pt",
    )
    device = input_device(model)
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    bundles = capture_targets(
        model,
        input_ids,
        config,
        attention_mask=attention_mask,
    )
    report = {
        "model": config.model.hf_id,
        "revision": config.model.revision,
        "architecture": describe(model),
        "input": {
            "prompt": args.prompt,
            "token_count": input_ids.shape[-1],
            "device": str(device),
        },
        "extraction": [summarize_bundle(bundle) for bundle in bundles.values()],
    }
    print(json.dumps(report, indent=2))
