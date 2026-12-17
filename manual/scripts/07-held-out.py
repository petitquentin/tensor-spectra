"""Chapter 7: whitened low rank measured on data it was not calibrated on.

The whitened curves of a run are in-sample: the weighting that chooses the approximation is the
one that measures it. This script measures the same approximations on other data:

- keys: the weighting comes from the queries of the first half of the prompt, the logit error
  is measured on the queries of the second half (all keys, all query heads of each KV head);
- values: the weighting comes from the attention of those first-half queries, the error of the
  attention output (exact keys, approximated values) is measured on the second half;
- weights: the weighting comes from the projection inputs of one prompt (qa_1), the error is
  measured on the inputs of another (qa_2).

For each matrix, three rank-k approximations are compared in the evaluation norm: the plain
truncated SVD, the whitened one calibrated on the other data, and the whitened one calibrated
on the evaluation data itself (the in-sample optimum that the run reports).

Run from the repository root, after the run of 07-whitening.yaml (GPU, about 6.5 minutes; the
mean curves are also written to runs/manual/ch07-whitening/held-out.json):
    uv run python manual/scripts/07-held-out.py
Arguments override the configuration, e.g. --model.device_map mps or cpu.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import torch

from tensor_spectra.config import load_config
from tensor_spectra.data import load_benchmark_samples
from tensor_spectra.extraction import capture_targets
from tensor_spectra.models import input_device, load_model_and_tokenizer

CONFIG = "manual/configs/07-whitening.yaml"
OUTPUT = Path("runs/manual/ch07-whitening/held-out.json")
FRACTIONS = (0.0625, 0.125, 0.25, 0.375, 0.5, 0.75)
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "gate_proj", "down_proj")


def root(gram: torch.Tensor) -> torch.Tensor:
    """Symmetric square root of a Gram matrix: F with F F^T = gram."""
    values, vectors = torch.linalg.eigh(gram)
    return (vectors * values.clamp_min(0).sqrt()) @ vectors.T


def left_basis(matrix: torch.Tensor, factor: torch.Tensor | None) -> torch.Tensor:
    """Left singular vectors of M F (of M without a factor): the best rank-k approximation in
    the norm ||(M - M_hat) F|| is U_k U_k^T M."""
    weighted = matrix if factor is None else matrix @ factor
    return torch.linalg.svd(weighted, full_matrices=False)[0]


def errors(matrix, factor_eval, bases, ranks):
    """Relative errors ||(M - U_k U_k^T M) F_e|| / ||M F_e|| for each basis and rank."""
    target = matrix @ factor_eval
    total = target.square().sum()
    return {
        name: [
            float((1 - (basis[:, :k].T @ target).square().sum() / total).clamp_min(0).sqrt())
            for k in ranks
        ]
        for name, basis in bases.items()
    }


def ranks_for(matrix: torch.Tensor) -> list[int]:
    return [math.ceil(f * min(matrix.shape)) for f in FRACTIONS]


SUMMARY: dict[str, dict[str, list[float]]] = {}


def report(title: str, curves: dict[str, list[list[float]]]) -> None:
    """Print the mean curves and keep them for held-out.json."""
    SUMMARY[title] = {
        name: [round(v, 6) for v in torch.tensor(rows).mean(dim=0).tolist()]
        for name, rows in curves.items()
    }
    print(title)
    print("  fraction " + " ".join(f"{f:>7.4f}" for f in FRACTIONS))
    for name, rows in curves.items():
        mean = torch.tensor(rows).mean(dim=0)
        print(f"  {name:<9}" + " ".join(f"{v:7.3f}" for v in mean.tolist()))


def cpu64(value: torch.Tensor) -> torch.Tensor:
    return value.detach().to("cpu").to(torch.float64)  # MPS cannot cast to float64


config = load_config(CONFIG, sys.argv[1:])
model, tokenizer = load_model_and_tokenizer(config)
samples = load_benchmark_samples(config, tokenizer)
device = input_device(model)


def capture(sample, targets):
    ids = sample.input_ids.to(device)
    return capture_targets(model, ids, config, attention_mask=torch.ones_like(ids), targets=targets)


def right_errors(weighted_eval, bases, ranks):
    """Relative errors ||F_e (M - M R_k R_k^T)|| / ||F_e M|| for right bases R (d x d)."""
    total = weighted_eval.square().sum()
    return {
        name: [
            float((1 - (weighted_eval @ basis[:, :k]).square().sum() / total).clamp_min(0).sqrt())
            for k in ranks
        ]
        for name, basis in bases.items()
    }


def attention_values(queries, keys, values, rows):
    """[P_h[rows] V for each query head h], stacked: the causal attention outputs (float64).

    The probabilities are computed in float32 on the GPU, plain causal 1/sqrt(d) attention
    (Qwen2.5-0.5B has no sliding window and no soft-capping)."""
    k32, v32 = keys.to(device, torch.float32), values.to(device, torch.float32)
    T, d = keys.shape
    mask = torch.ones(T, T, dtype=torch.bool, device=device).tril()[rows]
    outputs = []
    for query in queries:
        logits = query[rows].to(device, torch.float32) @ k32.T / math.sqrt(d)
        probabilities = torch.softmax(logits.masked_fill(~mask, -torch.inf), dim=-1)
        outputs.append(cpu64(probabilities @ v32))
    return torch.cat(outputs)


# KV cache: calibrate on the queries of the first half of each prompt, evaluate on the second.
key_all: dict[str, list[list[float]]] = defaultdict(list)
key_curves: dict[str, list[list[float]]] = defaultdict(list)
value_all: dict[str, list[list[float]]] = defaultdict(list)
value_curves: dict[str, list[list[float]]] = defaultdict(list)
for sample in samples:
    bundles = capture(sample, ["queries.Q", "kv_cache.K", "kv_cache.V"])
    queries = defaultdict(dict)
    for record in bundles["queries.Q"].records:
        queries[record.layer][record.unit] = cpu64(record.matrix)
    values = {(r.layer, r.unit): cpu64(r.matrix) for r in bundles["kv_cache.V"].records}
    key_records = bundles["kv_cache.K"].records
    group = len(bundles["queries.Q"].records) // len(key_records)  # 7 query heads per KV head
    for record in key_records:
        keys = cpu64(record.matrix)
        readers = [queries[record.layer][group * record.unit + i] for i in range(group)]
        T = keys.shape[0]
        half = T // 2
        ranks = ranks_for(keys)
        # Keys, weighted by the queries (right side).
        every = torch.cat(readers)
        first = torch.cat([q[:half] for q in readers])
        second = torch.cat([q[half:] for q in readers])
        factor_all = root(every.T @ every)
        factor_eval = root(second.T @ second)
        plain = left_basis(keys, None)
        bases = {"plain": plain, "in-sample": left_basis(keys, factor_all)}
        for name, row in errors(keys, factor_all, bases, ranks).items():
            key_all[name].append(row)
        bases = {
            "plain": plain,
            "held-out": left_basis(keys, root(first.T @ first)),
            "in-sample": left_basis(keys, factor_eval),
        }
        for name, row in errors(keys, factor_eval, bases, ranks).items():
            key_curves[name].append(row)
        # Values, weighted by the attention of the same queries (left side), exact keys.
        value = values[(record.layer, record.unit)]
        out_all = attention_values(readers, keys, value, slice(0, T))
        heads = out_all.view(group, T, -1)
        out_first = heads[:, :half].reshape(-1, heads.shape[2])
        out_second = heads[:, half:].reshape(-1, heads.shape[2])
        plain_right = torch.linalg.svd(value, full_matrices=False)[2].T
        bases = {
            "plain": plain_right,
            "in-sample": torch.linalg.svd(out_all, full_matrices=False)[2].T,
        }
        for name, row in right_errors(out_all, bases, ranks).items():
            value_all[name].append(row)
        bases = {
            "plain": plain_right,
            "held-out": torch.linalg.svd(out_first, full_matrices=False)[2].T,
            "in-sample": torch.linalg.svd(out_second, full_matrices=False)[2].T,
        }
        for name, row in right_errors(out_second, bases, ranks).items():
            value_curves[name].append(row)
    print(f"kv: sample {sample.task} {sample.actual_length} tokens done", flush=True)
report("kv_cache.K, logit error on all queries", key_all)
report("kv_cache.K, logit error on the queries of the second half", key_curves)
report("kv_cache.V, output error (values only) on all queries", value_all)
report("kv_cache.V, output error (values only) on the queries of the second half", value_curves)

# Weights: calibrate on the inputs of the first qa_1 prompt, evaluate on the first qa_2 prompt.
calibrate, evaluate = samples[0], samples[2]
for name in PROJECTIONS:
    target = f"weights.{name}"
    first = capture(calibrate, [target])[target]
    second = capture(evaluate, [target])[target]
    curves: dict[str, list[list[float]]] = defaultdict(list)
    roots: dict[tuple[int, int | None], tuple[torch.Tensor, torch.Tensor]] = {}
    for record in first.records:
        key = (record.layer, record.unit)
        inputs_cal = cpu64(first.calibration[key])
        inputs_eval = cpu64(second.calibration[key])
        # q/k/v (and up/gate) heads share their inputs: one pair of roots per layer.
        cache_key = (record.layer, record.unit if name == "o_proj" else None)
        if cache_key not in roots:
            roots[cache_key] = (root(inputs_cal.T @ inputs_cal), root(inputs_eval.T @ inputs_eval))
        factor_cal, factor_eval = roots[cache_key]
        weight = cpu64(record.matrix)
        bases = {
            "plain": left_basis(weight, None),
            "held-out": left_basis(weight, factor_cal),
            "in-sample": left_basis(weight, factor_eval),
        }
        for method, row in errors(weight, factor_eval, bases, ranks_for(weight)).items():
            curves[method].append(row)
    report(f"{target}, output error on the inputs of another prompt", curves)

OUTPUT.write_text(json.dumps({"fractions": FRACTIONS, "curves": SUMMARY}, indent=1) + "\n")
print(f"Wrote {OUTPUT}")
