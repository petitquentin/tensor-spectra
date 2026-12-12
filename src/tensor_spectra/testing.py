"""Deterministic synthetic bundles for golden tests and performance benchmarks.

The generators build structured (decaying-spectrum, layer-correlated) matrices so that
spectral, cross-layer, clustering, and approximation results are well conditioned and
numerically stable across runs. They never load a model or touch the network.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from tensor_spectra.extraction import MatrixRecord, TargetBundle

_TOKEN_AXES = {"rows": "tokens", "cols": "channels"}
_ATTENTION_AXES = {"rows": "query_tokens", "cols": "key_tokens"}
_WEIGHT_AXES = {"rows": "out_dim", "cols": "in_dim"}


@dataclass(frozen=True, slots=True)
class SyntheticShape:
    """Model-like dimensions used to build a consistent set of synthetic bundles."""

    n_layers: int = 6
    n_q_heads: int = 4
    n_kv_heads: int = 2
    d_head: int = 8
    hidden_size: int = 32
    seq_len: int = 24
    layer_blocks: int = 3


PRESETS: dict[str, SyntheticShape] = {
    "golden": SyntheticShape(),
    "tinyllama": SyntheticShape(
        n_layers=22, n_q_heads=32, n_kv_heads=4, d_head=64, hidden_size=2048, seq_len=512
    ),
    "llama32-1b": SyntheticShape(
        n_layers=16, n_q_heads=32, n_kv_heads=8, d_head=64, hidden_size=2048, seq_len=512
    ),
    "llama31-8b": SyntheticShape(
        n_layers=32, n_q_heads=32, n_kv_heads=8, d_head=128, hidden_size=4096, seq_len=512
    ),
}


def _generator(seed: int) -> torch.Generator:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


def _orthonormal(rows: int, cols: int, generator: torch.Generator) -> torch.Tensor:
    gaussian = torch.randn(rows, cols, generator=generator, dtype=torch.float64)
    return torch.linalg.qr(gaussian, mode="reduced").Q


def synthetic_matrix(
    rows: int,
    cols: int,
    *,
    seed: int,
    decay: float = 0.8,
    noise: float = 0.02,
    shared: torch.Tensor | None = None,
    shared_weight: float = 0.0,
) -> torch.Tensor:
    """Return a float32 matrix with a power-law spectrum plus small isotropic noise.

    ``shared`` (same shape) is blended in with ``shared_weight`` to correlate matrices,
    e.g. layers of the same synthetic depth block.
    """
    generator = _generator(seed)
    rank = min(rows, cols)
    left = _orthonormal(rows, rank, generator)
    right = _orthonormal(cols, rank, generator)
    spectrum = torch.tensor(
        [10.0 * (index + 1) ** -decay for index in range(rank)], dtype=torch.float64
    )
    matrix = (left * spectrum) @ right.T
    matrix = matrix + noise * torch.randn(rows, cols, generator=generator, dtype=torch.float64)
    if shared is not None and shared_weight:
        matrix = (1 - shared_weight) * matrix + shared_weight * shared.to(torch.float64)
    return matrix.to(torch.float32).contiguous()


def activation_bundle(
    target: str,
    *,
    n_layers: int,
    n_units: int | None,
    rows: int,
    cols: int,
    seed: int,
    layer_blocks: int = 3,
    rope_applied: bool | None = None,
) -> TargetBundle:
    """Build an activation bundle whose layers form ``layer_blocks`` correlated groups."""
    units: Sequence[int | None] = [None] if n_units is None else range(n_units)
    anchors = {
        block: synthetic_matrix(rows, cols, seed=seed * 1_000 + 999 - block, decay=1.0)
        for block in range(layer_blocks)
    }
    records = [
        MatrixRecord(
            target=target,
            layer=layer,
            unit=unit,
            matrix=synthetic_matrix(
                rows,
                cols,
                seed=seed * 1_000 + layer * 37 + (0 if unit is None else unit + 1),
                shared=anchors[layer * layer_blocks // n_layers],
                shared_weight=0.6,
            ),
            axes=dict(_TOKEN_AXES),
            flags={"rope_applied": rope_applied, "hook_point": None},
        )
        for layer in range(n_layers)
        for unit in units
    ]
    return TargetBundle(
        target=target,
        static=False,
        records=records,
        meta={
            "n_layers": n_layers,
            "n_units": len(units),
            "R": rows,
            "C": cols,
            "runtime_dtype": "float32",
            "kernel_forced": False,
        },
    )


def attention_probs_bundle(shape: SyntheticShape, *, seed: int) -> TargetBundle:
    """Build causal row-stochastic attention matrices per layer and query head."""
    length = shape.seq_len
    mask = torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1)
    records = []
    for layer in range(shape.n_layers):
        for unit in range(shape.n_q_heads):
            generator = _generator(seed * 1_000 + layer * 37 + unit)
            logits = torch.randn(length, length, generator=generator, dtype=torch.float64)
            probabilities = torch.softmax(logits.masked_fill(mask, -math.inf), dim=-1)
            records.append(
                MatrixRecord(
                    target="attention_probs",
                    layer=layer,
                    unit=unit,
                    matrix=probabilities.to(torch.float32).contiguous(),
                    axes=dict(_ATTENTION_AXES),
                    flags={"rope_applied": None, "hook_point": "eager_attention_probs"},
                )
            )
    return TargetBundle(
        target="attention_probs",
        static=False,
        records=records,
        meta={
            "n_layers": shape.n_layers,
            "n_units": shape.n_q_heads,
            "R": length,
            "C": length,
            "runtime_dtype": "float32",
            "kernel_forced": True,
        },
    )


def weight_bundle(target: str, *, n_layers: int, rows: int, cols: int, seed: int) -> TargetBundle:
    """Build a static (model-only) weight bundle with one matrix per layer.

    Each matrix has a deterministic output bias (read only by ``analysis.offset``).
    """
    records = [
        MatrixRecord(
            target=target,
            layer=layer,
            unit=None,
            matrix=synthetic_matrix(rows, cols, seed=seed * 1_000 + layer, decay=0.5),
            axes=dict(_WEIGHT_AXES),
            flags={"rope_applied": None, "hook_point": f"state_dict.{target}.weight"},
        )
        for layer in range(n_layers)
    ]
    return TargetBundle(
        target=target,
        static=True,
        records=records,
        meta={
            "n_layers": n_layers,
            "n_units": 1,
            "R": rows,
            "C": cols,
            "runtime_dtype": "float32",
            "kernel_forced": False,
        },
        output_biases={
            (layer, None): torch.linspace(-0.5, 0.5, rows) * (layer + 1)
            for layer in range(n_layers)
        },
    )


ALL_TARGETS = (
    "kv_cache.K",
    "kv_cache.V",
    "queries.Q",
    "hidden_states",
    "attention_probs",
    "weights.up_proj",
)


def synthetic_bundles(
    shape: SyntheticShape | str = "golden",
    *,
    targets: Sequence[str] = ALL_TARGETS,
    seed: int = 7,
) -> dict[str, TargetBundle]:
    """Return deterministic bundles for the requested targets and model-like shape."""
    resolved = PRESETS[shape] if isinstance(shape, str) else shape
    builders = {
        "kv_cache.K": lambda: activation_bundle(
            "kv_cache.K",
            n_layers=resolved.n_layers,
            n_units=resolved.n_kv_heads,
            rows=resolved.seq_len,
            cols=resolved.d_head,
            seed=seed + 1,
            layer_blocks=resolved.layer_blocks,
            rope_applied=True,
        ),
        "kv_cache.V": lambda: activation_bundle(
            "kv_cache.V",
            n_layers=resolved.n_layers,
            n_units=resolved.n_kv_heads,
            rows=resolved.seq_len,
            cols=resolved.d_head,
            seed=seed + 2,
            layer_blocks=resolved.layer_blocks,
            rope_applied=False,
        ),
        "queries.Q": lambda: activation_bundle(
            "queries.Q",
            n_layers=resolved.n_layers,
            n_units=resolved.n_q_heads,
            rows=resolved.seq_len,
            cols=resolved.d_head,
            seed=seed + 3,
            layer_blocks=resolved.layer_blocks,
            rope_applied=True,
        ),
        "hidden_states": lambda: activation_bundle(
            "hidden_states",
            n_layers=resolved.n_layers + 1,
            n_units=None,
            rows=resolved.seq_len,
            cols=resolved.hidden_size,
            seed=seed + 4,
            layer_blocks=resolved.layer_blocks,
        ),
        "attention_probs": lambda: attention_probs_bundle(resolved, seed=seed + 5),
        "weights.up_proj": lambda: weight_bundle(
            "weights.up_proj",
            n_layers=resolved.n_layers,
            rows=2 * resolved.hidden_size,
            cols=resolved.hidden_size,
            seed=seed + 6,
        ),
    }
    unknown = set(targets) - set(builders)
    if unknown:
        raise KeyError(f"no synthetic builder for targets: {sorted(unknown)}")
    return {target: builders[target]() for target in targets}
