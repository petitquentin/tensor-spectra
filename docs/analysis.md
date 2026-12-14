# Analysis

Metrics computed for every `(target, layer, unit)` matrix, across layers, and under approximation, plus how results are persisted. The full field reference is [model-analysis-output.md](model-analysis-output.md); metric definitions follow [history/SPECS.md §10](history/SPECS.md).

## Core spectral engine

The engine is a pure matrix-to-dictionary function using an fp32 economy SVD. It computes the
norms, stable/effective/numerical/energy ranks, condition number, power-law or exponential decay,
row/column norm summaries, per-column dynamic range and kurtosis, and optional coherence/top-k
singular vectors described in the specification.

In a run, matrices whose smaller side has at least 128 entries and whose target has
approximation curves skip the fp32 SVD: the engine reads the float64 decomposition that
approximation and cross-layer analysis share (see below), rounded to float32, and the result
says `analysis_dtype: float64`. Its singular values are at least as accurate as an fp32 SVD;
singular vectors may come out with the opposite sign (they are only defined up to sign).

```python
import torch

from tensor_spectra.spectral import SpectralOptions, analyze_matrix

matrix = torch.randn(128, 64)
metrics = analyze_matrix(
    matrix,
    SpectralOptions(compute_singular_vectors=False),
)
print(metrics["rank"]["stable"])
```

Externally computed top-k spectra can be passed to `analyze_spectrum`. Metrics that are not exact
without the missing tail carry explicit `partial_lower_bound`, `lower_bound`, or
`partial_top_k_normalization` statuses. NaN/Inf inputs return `valid: false` with an issue flag;
they do not enter the SVD or crash the analysis run.

## Analysis orchestration

`analysis.run` applies the spectral engine over every normalized `(target, layer, unit)` record without
target-specific assumptions:

```python
from tensor_spectra.analysis import run

result = run(bundles, config)
```

Per-layer and per-model summaries report the mean, p99, finite count, and non-finite count for each
scalar metric. Depth trends include stable rank, effective rank, and every configured energy-rank
threshold. Optional singular vectors enable cross-unit principal angles. Output granularity controls
whether unit, layer, or only model summaries are retained; `summary`, `spectra`, and `full`
verbosity respectively retain no spectra, singular values, or singular values plus vectors and raw
matrices.

Set `analysis.per_row_value_stats` or `analysis.per_col_value_stats` to retain optional per-row or
per-column vectors for value minima, maxima, sign counts, mean, median, variance, standard
deviation, and quartiles.

### Whole-layer and layer-group matrices

Extraction yields one matrix per unit: a head (`[tokens, d_head]`), or the whole layer for
`hidden_states` and `mlp_activations`. `analysis.compose` chooses which matrices are analyzed for
targets whose rows are tokens (`kv_cache.*`, `queries.Q`, `hidden_states`, `mlp_activations`):

| `compose` | Matrix per record | Record `layer` |
|---|---|---|
| `unit` (default) | one unit (head), `[T, d_head]` | decoder layer |
| `layer` | all heads of a layer side by side, `[T, units * d_head]` | decoder layer |
| `layer_group` | `layer_group_size` consecutive layers, `[T, G * units * d_head]` | group index |

Columns are ordered layer by layer, then head by head. Composition is not the same as
`analysis.granularity: per_layer`, which only averages per-head metrics: here the spectrum,
cross-layer similarity and approximation curves are those of the concatenated matrix. Layers left
over when the layer count is not a multiple of `layer_group_size` are dropped, so every matrix
keeps one shape; the target result's `composition` block lists the groups and the dropped layers.
Attention probabilities and weights are not composed (their `composition` block gives the reason),
and attention-aware approximation still evaluates each query head against its KV head. One
composition per run: run again to compare per-head and whole-layer spectra. Composition is
refused with `targets.kv_cache.expand_gqa` (repeated heads would inflate the rank) and with
whitened KV approximation. A composed target holds a second copy of its matrices during its
analysis.

### Offset diagnostics and singular-value ratios

A constant row added to every token (a projection bias, or the mean input seen through the
projection) puts a rank-one component `1 mu^T` in a `[tokens, channels]` matrix, with
`sigma_1 >= sqrt(L) ||mu||`. Enable the diagnostics for token-row targets with:

```yaml
targets:
  selected: [kv_cache.K, kv_cache.V]
  kv_cache: {source: hooks, rope: pre}   # pre-RoPE keys: the bias is still a constant row
analysis:
  compose: layer                         # optional: [L, H_kv * d_head] matrices
  sigma_ratios: [10]                     # kappa = sigma_1 / sigma_10
  offset:
    enabled: true
    centered_spectrum: true              # also analyze A - 1 mu^T
```

Each matrix then reports `sqrt(L) ||mu|| / sigma_1`, the alignment of `u_1` with the constant
direction, and, when the projection has a bias `b` (read from `k_proj.bias`, `v_proj.bias`,
`q_proj.bias`), `sqrt(L) ||b|| / sigma_1`, `cos(mu, b)` and `||mu - b||`, which separates the bias
from the mean-input term `W h_bar`. The centered spectrum shows what remains once the offset is
removed. Diagnostics use the shared float64 decomposition; the centered spectrum adds one fp32 SVD
per matrix. Fields are listed in [Model Analysis Output](model-analysis-output.md#per-matrix-spectral-metrics).

The same switch gives weight targets (`weights.*`, `W` of shape `[out_dim, in_dim]`) the size of
their output bias `b`: `||b||`, `||b|| / sigma_1(W)`, `||b|| / ||W||_F` and `|cos(u_1, b)|`, the
alignment of the bias with the leading output direction of `W`. With
`targets.weights.per_head_split`, each q/k/v head gets its slice of the bias; `o_proj` heads
(column blocks) share one output bias and report none. Plotted against depth,
`metric_depth` with `--metrics offset.bias.norm` shows `||b||` for weights and activations alike.

See [Model Analysis Output](model-analysis-output.md) for the complete list of fields and
metrics currently calculated during analysis.

## Cross-layer similarity and clustering

Cross-layer analysis compares layer representations with linear CKA, principal-angle/Grassmann similarity,
spectral-profile divergence, and optional Procrustes or raw Frobenius measures. Activation units
are concatenated on their shared token axis; static weights use input/output singular subspaces,
where token-anchored CKA is explicitly disabled. Results include symmetric similarity matrices,
adjacent-layer trajectories, deterministic clustering labels/linkage, silhouette scores, and
cross-target adjusted Rand agreement.

Clustering is target-class aware: activation targets are clustered on
`cross_layer.clustering.metric` (default `cka`) and static weight targets on
`cross_layer.clustering.static_metric` (default `principal_angles`; `cka` is not accepted there).
The measure is computed for clustering even when it is not listed in `cross_layer.measures`.

`cross_layer.granularity: per_unit` enables identity or Hungarian unit matching. Set
`cross_layer.enabled: false` to skip this heavier analysis.

## Reconstruction approximation

Target-agnostic low-rank, quantization, and combined approximation curves are reported under each
target's `approximation` block. The public pure-function API is also available directly:

```python
from tensor_spectra.approx import combined_pareto, low_rank_curve, quantization_curve

low_rank = low_rank_curve(matrix, [1, 2, 4, 8])
quantized = quantization_curve(matrix, [2, 4, 8], granularity="per_col")
pareto = combined_pareto(matrix, [1, 2, 4], [2, 4, 8], [1.0, 2.0, 4.0])
```

Absolute and fractional ranks are supported. The curves only need the singular values and the
leading `max(ranks)` singular vectors. In a run, each per-layer matrix is decomposed once in
float64 and shared with cross-layer analysis (principal angles and spectral divergence) and,
for large matrices, the spectral engine. When the
smaller side has at least 128 entries, the decomposition comes from the eigendecomposition of
the smaller Gram matrix (`A Aᵀ` or `Aᵀ A`) instead of an SVD: 1.5x to 15x faster, with singular
values within about `1e-12 · σ₁` of an exact SVD. The analysis falls back to an exact SVD when a
requested leading singular value is below `1e-6 · σ₁`. Quantization implements affine or symmetric scales
per tensor, row, column, or flattened group, with optional percentile clipping. Combined analysis
quantizes the truncated-SVD factors and records factor bits, scale/zero-point overhead, bytes,
bits per original value, the complete surface, and budget-selected Pareto points.

### Factor quantization and centering

By default the combined analysis quantizes `A = U_k Σ_k` and `B = V_kᵀ` with the options and bit
widths of `approximation.quantization`, both factors at the same width. Each factor can be set
separately:

```yaml
approximation:
  center: column                 # approximate A - 1 muᵀ, add the exact mean back
  quantization: {bits: [2, 4, 8], granularity: per_row}
  combined:
    factorization: sqrt_sigma    # A = U_k Σ_k^½, B = Σ_k^½ V_kᵀ
    left:  {granularity: per_col}            # one scale per direction of A ([R, k])
    right: {granularity: per_row, bits: [4]} # one scale per direction of B ([k, C])
    occupied_levels: true        # distinct codes used per direction
```

Unset fields inherit `approximation.quantization`. Granularities apply to each factor as stored,
so "one scale per direction" is `per_col` for `A` and `per_row` for `B`. Setting `bits` on either
factor evaluates every pair of left and right widths. `occupied_levels` counts, for each direction,
how many of the `2^bits` codes the quantized values actually use, and their entropy.

`approximation.center: column` applies to every reconstruction curve and to the attention-aware
errors: the matrix minus its column mean is approximated, and the mean is added back exactly (32
bits per column, counted in the combined memory). Errors stay relative to the original matrix, so
a run with and without centering compare directly (for example the 4-bit per-row logit error
with and without the offset). The mean is taken over all `L` tokens of the sample, future tokens
included: a causal cache compressed online could not know it, so centered errors are an
idealized reference. Centering is one setting per run, and it is refused together with whitened
low-rank curves. `occupied_levels` is refused with 32-bit (unquantized) widths.

### Whitened (activation-aware) low rank

`approximation.low_rank.whiten: true` adds, next to the raw curve, the optimal rank-k error in
the norm that matters downstream (ASVD / SVD-LLM style). Each target is weighted by its own
calibration data:

| Target | Weighted error | Calibration (`source`) |
|---|---|---|
| `kv_cache.K` | `‖Q (K − K̂)ᵀ‖_F / ‖Q Kᵀ‖_F`: attention-logit error | the queries of every head reading this KV head (`queries.Q`) |
| `kv_cache.V` | `‖A (V − V̂)‖_F / ‖A V‖_F`: attention-output error | their causal attention probabilities `A` (`attention_probabilities`) |
| `weights.*` | `‖(W − Ŵ) Xᵀ‖_F / ‖W Xᵀ‖_F`: projection-output error | the inputs `X` that reached the projection (`inputs`) |

The best rank-k approximation in such a norm leaves the SVD tail of the weighted matrix as its
error, so the curve (`frobenius_error`, `spectral_error`, `energy_retained`, `k_0.95`) comes from
the weighted singular values. Whitening the cache needs `queries.Q` (and `kv_cache.K` for values)
with post-RoPE queries and keys; configuration validation enforces it. Projection inputs are
recorded by hooks during the forward pass of the sample that captures the weights; a run that
selects only `weights.*` targets reads the first benchmark sample for that purpose. The
target-level `whitening` block names that sample in `calibration_sample`, so the weighted
curves of weights, which sit under `model_level`, stay traceable to their input. No weighted
norm is defined for the other targets, which report `{"enabled": false, "reason": ...}`.

## Attention-aware approximation and RoPE comparison

Attention-aware analysis measures how KV approximation changes attention logits and causal attention outputs.
Enable it with queries and keys selected; values add the attention-output metric:

```yaml
targets:
  selected: [queries.Q, kv_cache.K, kv_cache.V]
approximation:
  attention_aware:
    enabled: true
```

Low-rank and quantization functional curves are matched by `(layer, head)`, including automatic
GQA/MQA query-to-KV head mapping. Full rank and the explicit 32-bit quantization point are exact
zero-error baselines.

The attention-output error approximates keys and values together, at the same rank or width.
To tell their effects apart, `separate_kv` also measures it with only the keys approximated
(exact values), then only the values (exact keys), as `attention_output_error_keys_only` and
`attention_output_error_values_only`. It needs `kv_cache.V` and triples the cost of the
attention outputs:

```yaml
approximation:
  attention_aware:
    enabled: true
    separate_kv: true
```

Every point is the error measured at that rank or bit width; curves are never smoothed. Low-rank
logit error is non-increasing in the rank by construction, but attention-output error and
quantization errors can rise from one point to the next, and such steps are reported as measured.

Attention outputs (and the attention probabilities that weight whitened `kv_cache.V`) are
recomputed as the model attends, layer by layer: its own logit scaling (`query_pre_attn_scalar`
for Gemma 2/3, `attention_multiplier` for Granite, `1/sqrt(d_head)` otherwise), logit
soft-capping (`softcap * tanh(logits / softcap)`, Gemma 2), and sliding-window masks (Mistral,
Mixtral, Phi-3, Starcoder2, the local layers of Gemma 2/3, Cohere2, GPT-OSS and of Qwen2/3 with
`use_sliding_window`): query `i` then sees keys `i - W < j <= i`. These are read from each
attention module (falling back to the model configuration), and the block records them under
`attention_model` when a layer departs from plain causal `1/sqrt(d_head)` attention. If a layer
has an attention feature that is not reproduced (attention sinks, bidirectional or chunked
attention), attention outputs are skipped for the whole block instead of reporting another
attention's errors: their curves are `null` and `attention_output_reason` names the layer and
the feature. Whitened `kv_cache.V` curves are skipped the same way (`whitening.enabled: false`
with that reason). Logit errors measure the raw scores `Q Kᵀ` over every query/key pair, before
scaling, soft-capping and masking, so they do not depend on the attention model and are always
computed.

Cost: logit errors use Gram matrices and never form the `[T, T]` logits. Attention outputs are
computed in float64 for the exact keys/values and every approximation, by blocks of 512 query
rows that only read the keys before them (and, with a sliding window, after the window start of
their first row), so masked keys are skipped (results are identical to a full masked softmax). This stage still grows as `T²` per query head.

By default keys are approximated after RoPE, as the cache stores them. To evaluate a compression
that works on pre-RoPE keys (where a projection bias is still a constant row), approximate them
before RoPE and rotate the approximation to compute the logits:

```yaml
targets:
  selected: [queries.Q, kv_cache.K, kv_cache.V]
  kv_cache: {source: hooks, rope: pre}
  queries: {rope: pre}            # or post; pre-RoPE queries are rotated too
approximation:
  center: column                  # optional: approximate K - 1 muᵀ, add mu back
  attention_aware:
    enabled: true
    key_space: pre
```

The hooks keep the rotation of each layer (the forward's `cos`/`sin` with the model's own
`apply_rotary_pos_emb`, so interleaved and partial RoPE are handled); the exact keys and every
approximation are rotated in float64 before the logit and output errors (in float32 for models
whose rotation casts to float32 itself, such as Cohere: a relative rounding of about 1e-7). Values are never
rotated. `key_space: pre` requires `targets.kv_cache.rope: pre`, and the default
`post` requires post-RoPE queries and keys: logits mixing pre- and post-RoPE operands are
refused. The reconstruction curves of `kv_cache.K` are then those of the pre-RoPE keys.

Pre- and post-RoPE spectra are compared in one run: the pre-RoPE capture is also rotated by
the model's own RoPE (the rotation recorded by the hooks, no second forward), and both are
composed and analyzed the same way under each target's `rope_comparison` block:

```yaml
targets:
  selected: [kv_cache.K, queries.Q]
  kv_cache: {source: hooks, rope: pre}
  queries: {rope: pre}
analysis:
  rope_comparison: true
```

It applies to `kv_cache.K` and `queries.Q` captured with `rope: pre` (at least one is
required). RoPE rotates each token row, so Frobenius norms match; the spectrum, stable and
effective ranks are what changes.

## JSON and NPZ result logging

The logger wraps an analysis tree in the schema-versioned reproducibility envelope and partitions
activation targets from static model-level targets:

```python
from tensor_spectra.logging import read, write

output_path = write(result, config, sample=sample)
reloaded = read(output_path)
```

Documents use schema version `3.0.0` and validate against the JSON Schema bundled with the package.
The major version changes when fields are renamed or removed, the minor version when optional
fields are added; readers accept every minor version of their major version, and `read` upgrades
documents written by TensorSpectra 0.x (schema `2.x`) on load (`logging.upgrade_document`).
The logger records the resolved config and hash, environment, timestamp, selected targets, sample
identity, optional model metadata, aggregates, and failures. NumPy/PyTorch values are converted
safely; non-finite JSON numbers become `null` with a neighboring `*_non_finite` flag.

When `output.save_sidecar_npz` is enabled, singular values, singular vectors, and raw matrices are
written to `result.npz`. JSON keys become `*_ref` URIs with target-namespaced entries, which can be
loaded with `resolve_array(reference, output_path)`.
