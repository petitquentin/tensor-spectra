"""Calibration data for activation-aware (whitened) low-rank approximation.

Whitening measures a low-rank approximation error in the norm that matters downstream
instead of the raw Frobenius norm (ASVD / SVD-LLM style):

- ``kv_cache.K``: ``||Q (K - K_hat)^T||_F``, the attention-logit error, weighted by the
  queries of every query head that reads this KV head (right/column weighting).
- ``kv_cache.V``: ``||A (V - V_hat)||_F``, the attention-output error, weighted by the
  causal attention probabilities ``A = softmax(Q K^T / sqrt(d) + mask)`` of those query
  heads (left/row weighting), with the layer's own scaling, soft-capping and sliding window
  when the model has them.
- ``weights.*``: ``||(W - W_hat) X^T||_F``, the projection-output error, weighted by the
  calibration inputs ``X`` that reached the projection during the forward pass (right/column
  weighting). The weights plugin captures them in ``TargetBundle.calibration``.

All of them come from the forward pass of one benchmark sample; the provider carries its
description (:class:`~tensor_spectra.results.CalibrationSample`) when the caller knows it, and
whitening blocks report it as ``calibration_sample``.

No input-weighted norm is defined for the other targets; they report why.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import torch

from tensor_spectra.approx.attention import (
    attention_probabilities,
    check_supported,
    unsupported_attention,
)
from tensor_spectra.config import TensorSpectraConfig
from tensor_spectra.extraction import AttentionSpec, MatrixRecord, TargetBundle
from tensor_spectra.results import CalibrationSample

Side = Literal["left", "right"]

_UNSUPPORTED_REASON = "no input-weighted norm is defined for this target"


@dataclass(frozen=True, slots=True)
class Calibration:
    """A record's matrix in its whitened norm: ``M F`` (right side) or ``F M`` (left side).

    The optimal rank-k error in that norm is the SVD tail of ``weighted``.
    """

    weighted: torch.Tensor
    side: Side
    source: str
    """``queries.Q`` (keys), ``attention_probabilities`` (values) or ``inputs`` (weights)."""
    sample_count: int


def cpu64(value: torch.Tensor) -> torch.Tensor:
    """Detached float64 CPU copy (move first: MPS has no float64)."""
    return value.detach().to(device="cpu").to(dtype=torch.float64)


def _symmetric_root(gram: torch.Tensor) -> torch.Tensor:
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    roots = eigenvalues.clamp_min(0).sqrt()
    return (eigenvectors * roots) @ eigenvectors.transpose(0, 1)


def weighting_factor(samples: torch.Tensor, side: Side) -> torch.Tensor:
    """Smallest factor ``F`` with ``F F^T`` (right) or ``F^T F`` (left) equal to ``S^T S``.

    ``samples`` holds one calibration sample per row, with as many columns as the matrix has
    columns (right) or rows (left). The samples themselves are a valid factor; when there are
    more samples than dimensions, the symmetric root of the Gram matrix is smaller. Both give
    identical weighted singular values.
    """
    value = cpu64(samples)
    if value.shape[0] > value.shape[1]:
        return _symmetric_root(value.transpose(0, 1) @ value)
    return value.transpose(0, 1) if side == "right" else value


def causal_probabilities(
    queries: torch.Tensor, keys: torch.Tensor, spec: AttentionSpec | None = None
) -> torch.Tensor:
    """Causally masked softmax attention probabilities ``[T, T]`` for one head (float64).

    ``spec`` gives the layer's scaling, logit soft-capping and sliding window, like the
    attention-aware analysis (default: plain causal mask, ``1/sqrt(d_head)`` scaling).
    """
    return attention_probabilities(cpu64(queries), cpu64(keys), spec)[1]


def _by_layer(bundle: TargetBundle) -> dict[int, list[MatrixRecord]]:
    grouped: dict[int, list[MatrixRecord]] = defaultdict(list)
    for record in bundle.records:
        grouped[record.layer].append(record)
    return {
        layer: sorted(records, key=lambda item: -1 if item.unit is None else item.unit)
        for layer, records in grouped.items()
    }


def _readers(query_count: int, kv_count: int, kv_index: int) -> range:
    """Query heads that read KV head ``kv_index`` (GQA/MQA groups are contiguous)."""
    if kv_count == query_count:
        return range(kv_index, kv_index + 1)
    if query_count % kv_count:
        raise ValueError(f"cannot map {query_count} query heads onto {kv_count} KV heads")
    group = query_count // kv_count
    return range(kv_index * group, (kv_index + 1) * group)


class CalibrationProvider:
    """Resolve the whitening calibration of each record from one sample's bundles.

    ``sample`` describes the benchmark sample whose forward pass produced ``bundles``; it is
    ``None`` when the caller does not know it (e.g. synthetic bundles).
    """

    def __init__(
        self,
        bundles: Mapping[str, TargetBundle],
        config: TensorSpectraConfig,
        sample: CalibrationSample | None = None,
    ):
        self._bundles = dict(bundles)
        self._config = config
        self.sample = sample
        query_bundle = self._bundles.get("queries.Q")
        key_bundle = self._bundles.get("kv_cache.K")
        self._queries = _by_layer(query_bundle) if query_bundle is not None else None
        self._keys = _by_layer(key_bundle) if key_bundle is not None else None
        self._attention = (
            (key_bundle.attention if key_bundle is not None else None)
            or (query_bundle.attention if query_bundle is not None else None)
            or {}
        )
        # Projection inputs are shared by every head of q/k/v (and up/gate): build each Gram
        # root once. Keyed by tensor identity; the bundles keep those tensors alive.
        self._input_roots: dict[int, torch.Tensor] = {}

    def unavailable_reason(self, target: str) -> str | None:
        """Why ``target`` cannot be whitened in this sample, or ``None`` when it can."""
        if target == "kv_cache.K":
            return None if self._queries is not None else "requires captured queries.Q"
        if target == "kv_cache.V":
            if self._queries is None or self._keys is None:
                return "requires captured queries.Q and kv_cache.K"
            values = self._bundles.get(target)
            layers = [] if values is None else [record.layer for record in values.records]
            return unsupported_attention(self._attention, layers)
        if target.startswith("weights."):
            bundle = self._bundles.get(target)
            if bundle is None or not bundle.calibration:
                return "no calibration inputs were captured for this projection"
            return None
        return _UNSUPPORTED_REASON

    def get(self, record: MatrixRecord) -> Calibration:
        target = record.target
        reason = self.unavailable_reason(target)
        if reason is not None:
            raise ValueError(f"{target} cannot be whitened: {reason}")
        matrix = cpu64(record.matrix)
        if target.startswith("weights."):
            inputs = self._bundles[target].calibration[(record.layer, record.unit)]  # type: ignore[index]
            if inputs.shape[0] <= inputs.shape[1]:
                weighted = matrix @ cpu64(inputs).transpose(0, 1)  # W X^T: [out, tokens]
            else:
                key = id(inputs)
                if key not in self._input_roots:
                    self._input_roots[key] = weighting_factor(inputs, "right")
                weighted = matrix @ self._input_roots[key]
            return Calibration(
                weighted,
                "right",
                "inputs",
                int(inputs.shape[0]),
            )
        assert self._queries is not None
        queries = self._queries[record.layer]
        kv_count = sum(1 for item in self._bundles[target].records if item.layer == record.layer)
        kv_index = 0 if record.unit is None else record.unit
        readers = [queries[index].matrix for index in _readers(len(queries), kv_count, kv_index)]
        if target == "kv_cache.K":
            samples = torch.cat([cpu64(reader) for reader in readers])
            return Calibration(
                matrix @ weighting_factor(samples, "right"),
                "right",
                "queries.Q",
                int(samples.shape[0]),
            )
        assert self._keys is not None
        keys = self._keys[record.layer][kv_index].matrix
        spec = self._attention.get(record.layer)
        check_supported(spec, record.layer)
        # ||[A_1; ...; A_g] (V - V_hat)||: stack each head's A_h V ([g T, d]) instead of
        # forming the [T, T] Gram, whose eigendecomposition is O(T^3).
        weighted = torch.cat(
            [causal_probabilities(query, keys, spec) @ matrix for query in readers]
        )
        return Calibration(
            weighted, "left", "attention_probabilities", len(readers) * keys.shape[0]
        )
