"""Attention-aware KV approximation errors and RoPE spectrum comparison."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np
import torch

from tensor_spectra.approx.attention import (
    attention_logits,
    attention_probabilities,
    first_visible_key,
    mask_outside_window_,
    unsupported_attention,
)
from tensor_spectra.approx.low_rank import (
    _matrix,
    center_columns,
    reconstruct,
    resolve_ranks,
    svd64,
)
from tensor_spectra.approx.quant import _quantize_dequantize_many
from tensor_spectra.config import TensorSpectraConfig
from tensor_spectra.extraction import AttentionSpec, MatrixRecord, TargetBundle


class FunctionalApproximationError(ValueError):
    """Raised when Q/K/V records cannot be aligned for functional analysis."""


def causal_attention(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    spec: AttentionSpec | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the logits (scaled and soft-capped, before masking) and attention output of one
    head, attending as ``spec`` says (default: causal, ``1 / sqrt(d_head)``)."""
    q = queries.detach().to(device="cpu").to(dtype=torch.float64)
    k = keys.detach().to(device="cpu").to(dtype=torch.float64)
    v = values.detach().to(device="cpu").to(dtype=torch.float64)
    if q.shape != k.shape or k.shape != v.shape:
        raise FunctionalApproximationError(
            "Q, K, and V must have the same [tokens, channels] shape"
        )
    logits, probabilities = attention_probabilities(q, k, spec)
    return logits, probabilities @ v


def _by_layer(bundle: TargetBundle) -> dict[int, list[MatrixRecord]]:
    grouped: dict[int, list[MatrixRecord]] = defaultdict(list)
    for record in bundle.records:
        grouped[record.layer].append(record)
    return {
        layer: sorted(records, key=lambda item: -1 if item.unit is None else item.unit)
        for layer, records in grouped.items()
    }


def _kv_record(records: list[MatrixRecord], query_index: int, query_count: int) -> MatrixRecord:
    if len(records) == query_count:
        return records[query_index]
    if query_count % len(records):
        raise FunctionalApproximationError(
            f"cannot map {query_count} query heads onto {len(records)} KV heads"
        )
    return records[query_index // (query_count // len(records))]


def _low_rank_versions(
    matrix: torch.Tensor, ranks: list[int], *, center: bool = False
) -> list[torch.Tensor]:
    """Rank-k reconstructions for every requested rank from a single SVD.

    ``center`` approximates ``A - 1 mu^T`` and adds the exact column mean back.
    """
    exact = matrix.detach().to(device="cpu").to(dtype=torch.float64)
    if all(rank >= min(matrix.shape) for rank in ranks):
        return [exact for _ in ranks]
    if center:
        centered, mean = center_columns(matrix)
        decomposition = svd64(centered)
        return [
            exact if rank >= min(matrix.shape) else reconstruct(decomposition, rank) + mean
            for rank in ranks
        ]
    decomposition = svd64(matrix)
    return [
        exact if rank >= min(matrix.shape) else reconstruct(decomposition, rank) for rank in ranks
    ]


def _quantized_versions(
    matrix: torch.Tensor, bits: list[int], config: TensorSpectraConfig
) -> list[torch.Tensor]:
    quantization = config.approximation.quantization
    value = _matrix(matrix)
    mean = value.mean(dim=0) if config.approximation.center == "column" else None
    return [
        quantized.value + mean if mean is not None else quantized.value
        for quantized in _quantize_dequantize_many(
            value - mean if mean is not None else value,
            bits,
            scheme=quantization.scheme,
            granularity=quantization.granularity,
            group_size=quantization.group_size,
            clip_percentile=quantization.clip_percentile,
        )
    ]


# Upper bound on the float64 [n, block, T] logits tensor materialized per batch of approximations.
_ATTENTION_BATCH_BYTES = 512 * 2**20
# Query rows per causal block: block i only reads the keys before its end, which skips almost
# all of the masked upper triangle (about 2x less work at T = 4096).
_QUERY_BLOCK = 512


def _gram(matrix: torch.Tensor) -> torch.Tensor:
    return matrix.transpose(0, 1) @ matrix


def _logit_errors(
    query_gram: torch.Tensor,
    key_gram: torch.Tensor,
    delta_grams: list[torch.Tensor],
) -> list[float]:
    """Relative Frobenius errors of Q K^T under each key approximation.

    Uses the exact identity ||Q A^T||_F^2 = <Q^T Q, A^T A>_F, so the [T, T] logits are
    never formed: cost is O(d^2) per approximation instead of O(T^2 d).
    """
    denominator = float((query_gram * key_gram).sum().clamp_min(0).sqrt().item())
    errors: list[float] = []
    for delta_gram in delta_grams:
        numerator = float((query_gram * delta_gram).sum().clamp_min(0).sqrt().item())
        if denominator == 0:
            errors.append(0.0 if numerator == 0 else math.inf)
        else:
            errors.append(numerator / denominator)
    return errors


def _causal_outputs(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    mask: torch.Tensor,
    spec: AttentionSpec | None = None,
) -> torch.Tensor:
    """Causal attention outputs for a batch ``[n, T, d]`` of keys/values (float64).

    Either batch may have size 1 and is then broadcast against the other (exact keys with
    approximated values, or the reverse).

    Query rows are processed in blocks of ``mask.shape[0]``: a block ending at row ``e`` only
    forms logits against the keys before ``e`` that it can see (with a sliding window, from
    the first key in the window of its first row) and masks its own diagonal square with
    ``mask``, the strict upper triangle of a ``[block, block]`` square. Masked entries
    contribute exactly zero to the softmax, so the result equals the full masked softmax.
    ``spec`` sets the scaling, soft-capping and sliding window (see :class:`AttentionSpec`).
    """
    tokens = queries.shape[0]
    block = mask.shape[0]
    batch = max(keys.shape[0], values.shape[0])
    outputs = values.new_empty((batch, tokens, values.shape[-1]))
    for start in range(0, tokens, block):
        end = min(start + block, tokens)
        low = first_visible_key(start, spec)
        logits = attention_logits(queries[start:end], keys[:, low:end], spec)
        logits[..., start - low :].masked_fill_(mask[: end - start, : end - start], -torch.inf)
        mask_outside_window_(logits, start, low, spec)
        outputs[:, start:end] = torch.softmax(logits, dim=-1) @ values[:, low:end]
    return outputs


def _output_errors(
    queries: torch.Tensor,
    baseline_output: torch.Tensor,
    approximated_keys: torch.Tensor,
    approximated_values: torch.Tensor,
    mask: torch.Tensor,
    spec: AttentionSpec | None = None,
) -> list[float | None]:
    """Relative attention-output errors for stacked ``[n, T, d]`` approximations.

    One of the two stacks may have size 1 (an exact operand shared by every approximation of
    the other). Approximations are processed in batches bounded by ``_ATTENTION_BATCH_BYTES``.
    """
    tokens = queries.shape[0]
    chunk = max(1, _ATTENTION_BATCH_BYTES // max(mask.shape[0] * tokens * 8, 1))
    denominator = torch.linalg.matrix_norm(baseline_output)
    count = max(len(approximated_keys), len(approximated_values))

    def batch(stack: torch.Tensor, start: int) -> torch.Tensor:
        return stack if len(stack) == 1 else stack[start : start + chunk]

    errors: list[float | None] = []
    for start in range(0, count, chunk):
        outputs = _causal_outputs(
            queries,
            batch(approximated_keys, start),
            batch(approximated_values, start),
            mask,
            spec,
        )
        differences = torch.linalg.matrix_norm(outputs - baseline_output).cpu()
        for difference in differences:
            if denominator == 0:
                errors.append(0.0 if difference == 0 else math.inf)
            else:
                errors.append(float(difference / denominator.item()))
    return errors


def _attention_output_errors(
    query: torch.Tensor,
    key: dict[str, Any],
    value: dict[str, Any],
    device: torch.device,
    masks: dict[tuple[int, str], torch.Tensor],
    spec: AttentionSpec | None = None,
    separate: bool = False,
) -> dict[str, dict[str, list[float | None]]]:
    """Low-rank and quantized output errors, on ``device`` (the caller falls back to the CPU
    on OOM): ``{"low_rank" | "quantization": {curve name: errors}}``.

    Keys and values are approximated together (``attention_output_error``); ``separate`` adds
    the errors with only the keys or only the values approximated, the other kept exact.
    """
    block = min(query.shape[0], _QUERY_BLOCK)
    mask_key = (block, str(device))
    if mask_key not in masks:
        masks[mask_key] = torch.triu(
            torch.ones(block, block, dtype=torch.bool, device=device), diagonal=1
        )
    mask = masks[mask_key]
    q = query.to(device)
    exact_key = key["exact"].to(device).unsqueeze(0)
    exact_value = value["exact"].to(device).unsqueeze(0)
    baseline = _causal_outputs(q, exact_key, exact_value, mask, spec)[0]
    errors: dict[str, dict[str, list[float | None]]] = {}
    for section, stack in (("low_rank", "low_rank_on"), ("quantization", "quantized_on")):
        keys, values = key[stack](device), value[stack](device)
        operands = {"attention_output_error": (keys, values)}
        if separate:
            operands[KEYS_ONLY] = (keys, exact_value)
            operands[VALUES_ONLY] = (exact_key, values)
        errors[section] = {
            name: _output_errors(q, baseline, approximated_keys, approximated_values, mask, spec)
            for name, (approximated_keys, approximated_values) in operands.items()
        }
    return errors


# Output-error curves with one operand approximated (attention_aware.separate_kv).
KEYS_ONLY = "attention_output_error_keys_only"
VALUES_ONLY = "attention_output_error_values_only"


def analyze_attention_aware(
    bundles: dict[str, TargetBundle], config: TensorSpectraConfig
) -> dict[str, Any]:
    """Measure logit/output error when K and optionally V are approximated.

    Output errors approximate keys and values together; with ``separate_kv``, they are also
    measured with only the keys, then only the values approximated (the other kept exact).

    Every reported value is the error measured at that rank or bit width. Low-rank logit
    errors are non-increasing in the rank by construction (the residual of a truncated SVD
    only loses orthogonal terms); attention-output and quantization errors carry no such
    guarantee and are reported as measured, including any non-monotone step.
    """
    if not config.approximation.attention_aware.enabled:
        return {"enabled": False, "reason": "attention_aware.enabled is false"}
    query_bundle = bundles.get("queries.Q")
    key_bundle = bundles.get("kv_cache.K")
    value_bundle = bundles.get("kv_cache.V")
    if query_bundle is None or key_bundle is None:
        return {
            "enabled": False,
            "reason": "attention-aware analysis requires captured queries.Q and kv_cache.K",
        }
    pre_rope = config.approximation.attention_aware.key_space == "pre"
    if pre_rope and key_bundle.rotations is None:
        raise FunctionalApproximationError(
            "pre-RoPE key approximation needs the RoPE of each layer, which the key hooks did "
            "not receive: the model has no rotary position embeddings (cos, sin) in its "
            "attention forward"
        )
    # rope_applied None (unknown, e.g. synthetic records) is taken as is.
    if any(record.flags.get("rope_applied") is False for record in query_bundle.records) and (
        not pre_rope or query_bundle.rotations is None
    ):
        raise FunctionalApproximationError(
            "attention logits need post-RoPE queries: capture them post-RoPE, or pre-RoPE "
            "with key_space='pre' so that they are rotated"
        )
    queries = _by_layer(query_bundle)
    keys = _by_layer(key_bundle)
    values = _by_layer(value_bundle) if value_bundle is not None else None
    if set(queries) != set(keys) or (values is not None and set(values) != set(keys)):
        raise FunctionalApproximationError("Q/K/V bundles must contain the same layers")
    # Logit errors compare raw scores Q K^T and do not depend on how the model turns them into
    # probabilities; attention outputs do (scaling, soft-capping, sliding window).
    specs = key_bundle.attention or query_bundle.attention or {}
    # Attention outputs recompute the softmax: a layer whose attention is not reproduced skips
    # them for the whole block (logit errors are still measured), so means stay comparable.
    output_reason = unsupported_attention(specs, queries) if values is not None else None
    if output_reason is not None:
        values = None
    d_head = query_bundle.records[0].matrix.shape[1]
    rank_ceiling = min(record.matrix.shape[1] for record in key_bundle.records)
    ranks = resolve_ranks(config.approximation.low_rank.ranks, (rank_ceiling, rank_ceiling))
    bits = sorted(set(config.approximation.quantization.bits))
    center = config.approximation.center == "column"
    separate = config.approximation.attention_aware.separate_kv
    output_curves = ["attention_output_error", *([KEYS_ONLY, VALUES_ONLY] if separate else [])]
    records: list[dict[str, Any]] = []
    # KV heads are shared by several query heads under GQA: approximate each KV matrix once,
    # together with the Gram matrices of its approximation errors (for logit errors).
    approximations: dict[int, dict[str, Any]] = {}

    def approximated(record: MatrixRecord, rotate: Any = None) -> dict[str, Any]:
        """Exact and approximated versions of a KV record; ``rotate`` maps them to the
        space the logits are computed in (pre-RoPE keys approximated, then rotated)."""
        if id(record) not in approximations:
            exact = record.matrix.detach().to(device="cpu").to(dtype=torch.float64)
            low_rank = _low_rank_versions(record.matrix, ranks, center=center)
            quantized = _quantized_versions(record.matrix, bits, config)
            if rotate is not None:
                exact = rotate(exact)
                low_rank = [rotate(item) for item in low_rank]
                quantized = [rotate(item) for item in quantized]
            stacks: dict[tuple[str, str], torch.Tensor] = {}

            def on_device(name: str, items: list[torch.Tensor]) -> Any:
                def get(device: torch.device) -> torch.Tensor:
                    key = (name, str(device))
                    if key not in stacks:
                        stacks[key] = torch.stack(items).to(device)
                    return stacks[key]

                return get

            approximations[id(record)] = {
                "exact": exact,
                "gram": _gram(exact),
                "low_rank_on": on_device("low_rank", low_rank),
                "quantized_on": on_device("quantized", quantized),
                "low_rank_delta_grams": [_gram(exact - item) for item in low_rank],
                "quantized_delta_grams": [_gram(exact - item) for item in quantized],
            }
        return approximations[id(record)]

    masks: dict[tuple[int, str], torch.Tensor] = {}
    for layer in sorted(queries):
        approximations.clear()
        query_records = queries[layer]
        for query_index, query_record in enumerate(query_records):
            key_record = _kv_record(keys[layer], query_index, len(query_records))
            value_record = (
                _kv_record(values[layer], query_index, len(query_records))
                if values is not None
                else None
            )
            # Approximations and causal attention are evaluated in float64 on the CPU;
            # keep every operand there even when capture ran on an accelerator.
            q = query_record.matrix.detach().to(device="cpu").to(dtype=torch.float64)
            if query_record.flags.get("rope_applied") is False:
                q = query_bundle.rotations[layer](q)  # type: ignore[index]
            key = approximated(
                key_record,
                key_bundle.rotations[layer] if pre_rope else None,  # type: ignore[index]
            )
            query_gram = _gram(q)
            low_rank_logits = _logit_errors(query_gram, key["gram"], key["low_rank_delta_grams"])
            quantized_logits = _logit_errors(query_gram, key["gram"], key["quantized_delta_grams"])
            if value_record is not None:
                value = approximated(value_record)
                # Softmax over [T, T] dominates; run it where the capture lives (GPU when
                # available, still float64) and fall back to the CPU if memory is short.
                # MPS has no float64: stay on the CPU there.
                device = query_record.matrix.device
                if device.type == "mps":
                    device = torch.device("cpu")
                spec = specs.get(layer)
                try:
                    outputs = _attention_output_errors(q, key, value, device, masks, spec, separate)
                except torch.OutOfMemoryError:
                    outputs = _attention_output_errors(
                        q, key, value, torch.device("cpu"), masks, spec, separate
                    )
            else:
                outputs = {
                    "low_rank": {name: [None] * len(ranks) for name in output_curves},
                    "quantization": {name: [None] * len(bits) for name in output_curves},
                }
            records.append(
                {
                    "layer": layer,
                    "query_unit": query_record.unit,
                    "kv_unit": key_record.unit,
                    "low_rank": {
                        "ranks": ranks,
                        "logit_error": low_rank_logits,
                        **outputs["low_rank"],
                    },
                    "quantization": {
                        "bits": bits,
                        "logit_error": quantized_logits,
                        **outputs["quantization"],
                    },
                }
            )

    def mean_curve(section: str, key: str) -> list[float | None]:
        curves = [record[section][key] for record in records]
        return [
            float(np.mean(values))
            if (values := [curve[index] for curve in curves if curve[index] is not None])
            else None
            for index in range(len(curves[0]))
        ]

    # Recorded only when some layer departs from plain causal 1/sqrt(d_head) attention, so the
    # results of other models are unchanged.
    attention_model = (
        [{"layer": layer, **specs[layer].describe(d_head)} for layer in sorted(specs)]
        if any(not spec.is_default(d_head) for spec in specs.values())
        else None
    )
    return {
        "enabled": True,
        **({"centered": True} if center else {}),
        **({"key_space": "pre"} if pre_rope else {}),
        **({"attention_model": attention_model} if attention_model is not None else {}),
        "has_values": value_bundle is not None,
        **({"attention_output_reason": output_reason} if output_reason is not None else {}),
        "low_rank": {
            "ranks": ranks,
            "logit_error": mean_curve("low_rank", "logit_error"),
            **{name: mean_curve("low_rank", name) for name in output_curves},
        },
        "quantization": {
            "bits": bits,
            "logit_error": mean_curve("quantization", "logit_error"),
            **{name: mean_curve("quantization", name) for name in output_curves},
        },
        "records": records,
    }
