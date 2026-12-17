# Model Analysis Output

This document lists the information currently calculated during a TensorSpectra
model analysis run. The runtime output is a schema-versioned `result.json`
document, with optional large arrays stored in a neighboring `result.npz`
sidecar when `output.save_sidecar_npz` is enabled.

## Result Document

Top-level result files use `schema_version: "3.0.0"` and contain these sections (documents
written by TensorSpectra 0.x use `2.0.0` and are upgraded when read, see
[Analyses](analysis.md#json-and-npz-result-logging)):

- `run`: reproducibility metadata for the full run.
- `model_level.targets`: analysis results for static model targets such as
  `weights.*`.
- `samples`: per-sample analysis results for activation targets such as
  `kv_cache.*`, `queries.Q`, `hidden_states`, `mlp_activations`, and
  `attention_probs`.
- `aggregates`: run-level aggregates of the activation targets over samples
  (see [Run-Level Aggregates](#run-level-aggregates)) and run summaries.
- `failures`: non-fatal extraction or analysis failures recorded during the run.

Every document is checked against `src/tensor_spectra/logging/result.schema.json` before it is
written and when it is read. The schema describes the envelope, the target results (layers,
per-matrix metrics, metric summaries, analysis blocks with their `enabled` flag), run aggregates
and cross-target agreement. Arrays moved to the sidecar appear as `<field>_ref` (`npz://...`),
and non-finite numbers as `null` with `<field>_non_finite: true`. Configuration-dependent
blocks (approximation curves, similarity measures) are only checked at their top level.

## Run Metadata

The `run` section records:

- `run_name`: configured run name.
- `config_hash`: stable SHA-256 hash of the resolved configuration.
- `config`: full resolved configuration serialized to JSON-compatible values.
- `targets_selected`: selected target names from the configuration.
- `model_metadata`: model identity and architecture information supplied by the
  runner.
- `environment`: Python, PyTorch, Transformers, NumPy, CUDA, GPU, operating
  system, and Git revision metadata.
- `timestamps.written_at`: UTC write timestamp.

The CLI runner currently adds these model metadata fields:

- `hf_id`: Hugging Face model ID.
- `revision`: pinned model revision.
- `dtype`: configured model runtime dtype.
- `attn_implementation`: configured attention implementation.
- `effective_attn_implementation`: `eager` when attention probabilities force
  eager attention.
- Architecture fields from model introspection: `n_layers`, `n_heads`,
  `n_kv_heads`, `d_head`, `d_ff`, `hidden_size`, `rope`, and `gqa_factor`.

## Sample Metadata

Each entry in `samples` records:

- `sample_id`: stable run-local sample index.
- `task`: benchmark task name.
- `sequence_length`: requested target sequence length.
- `token_length_actual`: actual token count analyzed.
- `source_index`: source dataset/sample index, or `null` when unavailable.
- `metadata`: benchmark-specific sample metadata. RULER samples include
  `tokenized_length` (tokens before truncation), `truncated_tokens`, and
  `truncation` (the `data.truncation` mode).
- `targets`: analyzed activation targets for that sample.

Static targets are stored once under `model_level.targets` and do not create
sample entries by themselves.

## Target Result

Every target result contains:

- `static`: whether the target comes from checkpoint weights rather than a model
  forward.
- `axes`: row and column axis semantics for the target.
- `meta`: extraction metadata.
- `granularity`: retained analysis granularity: `per_unit`, `per_layer`, or
  `per_model`.
- `composition` (only when `analysis.compose` is not `unit`): `mode` (`layer` or
  `layer_group`), `group_size`, `units_per_layer`, `groups` (source decoder layers of each
  record, whose `layer` is the group index) and `dropped_layers`. A target that cannot be
  composed reports `mode: unit`, the `requested` mode and a `reason`. Its `meta` then describes
  the composed matrices (`n_units: 1`, `n_layers` groups, `C` columns). The run-level
  `aggregates.per_target` entries repeat it.
- `model_summary`: aggregate statistics across all matrices in the target.
- `cross_layer_trends`: selected depth trends when enabled.
- `cross_unit_principal_angles`: same-layer unit-to-unit subspace comparisons
  when enabled and singular vectors are available.
- `inter_layer_similarity`: cross-layer similarity, distance, and clustering
  output when cross-layer analysis is enabled.
- `approximation`: reconstruction approximation curves when approximation
  analysis is enabled.
- `layers`: per-layer output when `analysis.granularity` is `per_unit` or
  `per_layer`.
- `rope_comparison` (`kv_cache.K` and `queries.Q` with `analysis.rope_comparison`): the
  pre-RoPE capture against the same matrices rotated by the model's RoPE, composed like the
  target and analyzed by the same fp32 engine. `records` hold, per `layer`/`unit`, `pre` and
  `post` (a subset of the spectral metrics under the same paths: `norms.spectral`,
  `norms.frobenius`, `rank.stable`, `rank.effective_entropy`, `energy_rank`,
  `condition_number`, and `sigma_ratios` when configured) and `spectrum_relative_change`
  (`||s_post - s_pre|| / ||s_pre||`); `summary` holds the mean of each `pre` / `post` metric
  over the records, keyed by dotted path (`rank.stable`, `energy_rank.0.9`), and the mean and
  max spectrum change;
  `composition` repeats the target's. A target captured after RoPE reports
  `enabled: false` and a `reason`.

The `meta` block records:

- `n_layers`: number of layers represented in the target.
- `n_units`: number of units per layer.
- `R`: matrix row count for activation targets.
- `C`: matrix column count for activation targets.
- `runtime_dtype`: dtype before conversion to the analysis dtype.
- `kernel_forced`: whether extraction forced a different attention kernel.

## Per-Matrix Spectral Metrics

For each matrix retained at `per_unit` granularity, TensorSpectra calculates:

- `unit`: unit/head index, or `null` for targets with one matrix per layer.
- `axes`: row and column semantics for the matrix.
- `flags.rope_applied`: whether RoPE has been applied when known.
- `flags.hook_point`: extraction hook point when relevant (`self_attn.pre_rope`,
  `self_attn.post_rope`).
- `flags.qk_norm_applied`: whether the model's normalization of the query/key projection
  (Qwen3 `q_norm`/`k_norm`) was applied (`false` with `qk_norm: skip`); `null` for targets and
  models without one.
- `shape`: matrix shape as `[rows, columns]`.
- `analysis_dtype`: precision of the decomposition the spectrum comes from: `float32` (the
  engine's own SVD), or `float64` when a run reused the float64 decomposition shared with
  approximation (smaller side of at least 128, target with approximation curves). Values are
  stored as float32 either way.
- `valid`: whether numerical analysis succeeded for this matrix.
- `issues`: issue flags such as `zero_matrix`, `non_finite_input`, or
  `invalid_spectrum`.
- `spectrum`: `full`, `truncated@k`, or `unavailable`.
- `singular_values`: singular values unless hidden by summary verbosity or moved
  to an NPZ sidecar.
- `norms.frobenius`: Frobenius norm.
- `norms.spectral`: largest singular value.
- `norms.nuclear`: sum of singular values.
- `rank.algebraic`: rank after the fp32 tolerance cutoff.
- `rank.stable`: stable rank, `||A||_F^2 / ||A||_2^2`.
- `rank.effective_entropy`: entropy effective rank over singular values.
- `rank.effective_entropy_squared`: entropy effective rank over squared singular
  values.
- `rank.numerical`: numerical rank for each configured relative tolerance.
- `energy_rank`: minimum rank needed to retain each configured energy threshold.
- `condition_number`: `sigma_1 / sigma_min` of the computed spectrum (a lower bound for
  truncated spectra), `null` with `condition_number_non_finite` when `sigma_min` is zero.
- `rank_deficient`: whether `sigma_min` is below the algebraic-rank tolerance
  `eps_fp32 * max(R, C) * sigma_1` (`rank.algebraic < min(R, C)`); the condition number then
  exceeds what a float32 spectrum resolves, and layer and model summaries count it under
  `non_finite_count` instead of averaging it. For truncated spectra, `true` when the top-k
  values already show it, `null` otherwise.
- `decay`: fitted singular-value decay model.
- `row_norm_stats`: row norm summary when `analysis.per_row_norms` is enabled.
- `col_norm_stats`: column norm summary and outlier count when
  `analysis.per_col_norms` is enabled.
- `column_stats`: per-column dynamic range and excess kurtosis when
  `analysis.per_col_norms` is enabled (vectors, stored in the NPZ sidecar as
  `dynamic_range_ref` / `excess_kurtosis_ref` when it is enabled).
- `row_value_stats`: per-row value-statistic vectors when
  `analysis.per_row_value_stats` is enabled.
- `col_value_stats`: per-column value-statistic vectors when
  `analysis.per_col_value_stats` is enabled.
- `coherence`: top-left-singular-vector coherence when singular vectors are
  computed.
- `singular_vectors`: retained left and right singular vectors when enabled and
  output verbosity is `full`.
- `matrix`: raw matrix only when output verbosity is `full`.
- `sigma_ratios`: `sigma_1 / sigma_k` keyed by each `k` of `analysis.sigma_ratios` (e.g.
  `{"10": ...}` for `kappa = sigma_1 / sigma_10`); `null` when the matrix has fewer than `k`
  singular values. When `sigma_k` is zero the ratio is infinite, written as `null` with
  `"<k>_non_finite": true` in JSON. Absent when `analysis.sigma_ratios` is empty.
- `offset`: offset diagnostics when `analysis.offset.enabled`: column mean and bias for targets
  whose rows are tokens, output bias for weight targets (see below).
- `centered_spectrum`: spectrum-derived metrics (`singular_values`, `norms`, `rank`, `energy_rank`,
  `condition_number`, `rank_deficient`, `decay`, `sigma_ratios`) of the column-centered matrix `A - 1 mu^T`, with
  `analysis.offset.centered_spectrum` (on by default with `offset`).

The `offset` block describes `A` (`[L, C]`, tokens x channels) through its column mean
`mu = A^T 1 / L`. Since `sigma_1 >= sqrt(L) ||mu||`, `mean_to_sigma1` lies in `[0, 1]`:

- `rows`: `L`.
- `column_mean_norm`: `||mu||`.
- `sqrt_rows_mean_norm`: `sqrt(L) ||mu||`, the norm of the mean component `1 mu^T`.
- `mean_to_sigma1`: `sqrt(L) ||mu|| / sigma_1`.
- `mean_energy_fraction`: `L ||mu||^2 / ||A||_F^2`, the share of the energy in the mean.
- `cos_u1_ones`: `|cos(u_1, 1 / sqrt(L))|`, close to 1 when the leading left singular vector is
  the constant direction.
- `cos_v1_mean`: `|cos(v_1, mu)|`.
- `bias`: when the projection adds a bias `b` to every row (pre-RoPE keys, values, pre-RoPE
  queries; `null` otherwise, with `bias_reason`): `norm` (`||b||`), `sqrt_rows_norm`
  (`sqrt(L) ||b||`, the prediction of `sigma_1` when the bias dominates), `to_sigma1`
  (`sqrt(L) ||b|| / sigma_1`), `cos_mean` (`cos(mu, b)`), `residual_mean_norm` (`||mu - b||`,
  the part of the mean due to the mean input, `W h_bar`), and `cos_v1` (`|cos(v_1, b)|`).
  Post-RoPE keys and queries get `bias: null`: RoPE rotates the bias differently at each
  position. A projection normalization applied after the bias (`qk_norm: apply` on a model with
  one) also gives `bias: null`. Composed matrices concatenate the biases of their heads.

For weight targets (`W` of shape `[out_dim, in_dim]`, output `W x + b`), the `offset` block holds
only `bias`, or `bias: null` with `bias_reason` when the projection has no bias (or the record is
a per-head `o_proj` block, whose heads share one output bias):

- `bias.norm`: `||b||` (the head's slice of the bias for per-head q/k/v records).
- `bias.to_sigma1`: `||b|| / sigma_1(W)`.
- `bias.to_frobenius`: `||b|| / ||W||_F`.
- `bias.cos_u1`: `|cos(u_1, b)|`, the alignment of the bias with the leading output direction.

Cosines are absolute values (singular vectors have no sign); ratios are `null` when their
denominator is zero. Every scalar is summarized like the other metrics (`offset.mean_to_sigma1`,
`offset.bias.to_sigma1`, `centered_spectrum.rank.stable`, `sigma_ratios.10`, ...).

The `decay` block records:

- `type`: `power_law` or `exponential`.
- `alpha`: fitted power-law coefficient, when `type` is `power_law`.
- `beta`: fitted exponential coefficient, when `type` is `exponential`.
- `r2`: coefficient of determination for the log-linear fit.
- `index_range`: configured singular-value index range.
- `n_points`: number of singular values used by the fit.

The norm summaries contain `max`, `mean`, `p50`, and `p99`. Column norm summaries
also contain `outlier_count` and `outlier_threshold`.

The optional `row_value_stats` and `col_value_stats` blocks contain one vector per
statistic, aligned with the row or column index of the analyzed matrix:

- `min`: minimum value.
- `max`: maximum value.
- `positive_count`: number of values greater than zero.
- `negative_count`: number of values less than zero.
- `zero_count`: number of values exactly equal to zero.
- `mean`: arithmetic mean.
- `median`: median value.
- `variance`: population variance.
- `std`: population standard deviation.
- `q25`: first quartile.
- `q75`: third quartile.

For truncated spectra, `metric_status` marks metrics as exact, partial lower
bounds, lower bounds, partial top-k normalizations, or partial top-k fits.

Randomized `attention_probs` spectra (`targets.attention_probs.svd: randomized`) keep the
row/column statistics, computed exactly from the matrix; `coherence` and `singular_vectors`
come from the randomized leading vectors. Each matrix also records `svd`, its provenance:
`method` (`randomized`, or `exact` when the sketch would span the smaller side), `top_k`,
`oversampling`, `power_iterations`, `sketch_size`, and `seed`
(`seed + 1000003 * layer + head`). `svd` is not summarized into layer and model summaries.

## Layer And Model Summaries

TensorSpectra aggregates every scalar metric path with:

- `mean`: mean over finite values.
- `p99`: 99th percentile over finite values.
- `count`: number of finite values.
- `non_finite_count`: number of non-finite values omitted from finite aggregates.

These summaries appear in:

- `layers[].layer_summary`: aggregate over units in one layer.
- `model_summary`: aggregate over all matrices in the target.

When `analysis.cross_layer_summary` is enabled, `cross_layer_trends` contains:

- `stable_rank`: per-layer trend for `rank.stable`.
- `effective_entropy`: per-layer trend for `rank.effective_entropy`.
- `energy_rank`: per-layer trend for each configured energy threshold.

## Cross-Unit Principal Angles

`cross_unit_principal_angles` is enabled only when
`analysis.cross_unit_principal_angles` and
`analysis.compute_singular_vectors` are both enabled. It records:

- `enabled`: whether the calculation ran.
- `reason`: explanation when disabled.
- `top_k`: configured number of singular vectors.
- `by_layer`: per-layer pairwise comparisons.

Each layer entry records:

- `layer`: layer index.
- `mean`: mean pair angle for the layer.
- `pair_count`: number of compared unit pairs.
- `pairs`: retained only at `per_unit` granularity.

Each pair records `unit_a`, `unit_b`, `angles`, and `mean`. Angles are in radians, ascending,
computed in float64 from the leading left singular vectors; angles below π/4 come from the
sines rather than `acos` of the cosines, which is inaccurate near zero.

## Inter-Layer Similarity

`inter_layer_similarity` is controlled by the `cross_layer` configuration. When
enabled, it records:

- `enabled`: whether cross-layer analysis ran.
- `granularity`: `per_layer` or `per_unit`.
- `measures`: one result per configured measure.
- `clustering`: clustering over a selected similarity measure.
- `measure`, `layers`, `matrix`, and `adjacent_curve`: convenience copy of the
  first successful measure.

Supported measures are:

- `cka`: centered linear CKA over a shared token/sample axis. This is disabled
  for static weight targets.
- `principal_angles`: subspace comparison with angles, mean angle, chordal
  distance, normalized chordal distance, effective `top_k`, and subspace side.
- `spectral_divergence`: normalized singular-spectrum comparison with cosine
  similarity, Jensen-Shannon divergence, and normalized Jensen-Shannon distance.
- `procrustes`: relative Frobenius distance after optimal orthogonal alignment
  for shape-matched matrices.
- `raw`: relative Frobenius distance for shape-matched matrices.

Each successful measure records:

- `measure`: measure name.
- `layers`: layer indices.
- `matrix`: symmetric similarity matrix.
- `distance_matrix`: symmetric distance matrix.
- `adjacent_curve`: similarity between adjacent layers.
- `pair_details`: measure-specific pair details when available.

When `cross_layer.granularity` is `per_unit`, unit matching uses either
`hungarian` or `identity` matching and pair details include matched unit pairs.

Clustering records:

- `enabled`: whether clustering ran.
- `measure`: source similarity measure: `cross_layer.clustering.metric` for activation
  targets, `cross_layer.clustering.static_metric` for static weight targets.
- `method`: `agglomerative`, `spectral`, or `none`.
- `n_clusters`: selected cluster count.
- `labels`: cluster label for each layer.
- `linkage`: agglomerative linkage rows when applicable.
- `silhouette`: silhouette score.

Cross-target cluster agreement is calculated for targets with identical layer
sets, static weight targets included (in the sample that analyzed them). Per-sample values are in `aggregates.analysis_summaries[].cross_target`;
`aggregates.cross_target` and `aggregates.by_sequence_length.<S>.cross_target`
compare the run-level clusters (see below). Each target pair records
`adjusted_rand_index` and `layers`.

## Approximation Analysis

`approximation` is controlled by the `approximation` configuration. When disabled
or filtered out, the block records `enabled: false` and a `reason`.

When enabled, target-level approximation output contains:

- `enabled`: `true`.
- `low_rank`: aggregate low-rank reconstruction curves.
- `quantization`: aggregate quantization curves.
- `combined`: aggregate low-rank factor quantization/Pareto curves.
- `attention_aware`: attention-aware functional error block for `kv_cache.K` and
  `kv_cache.V` when Q/K/V requirements are satisfied.
- `records`: per-matrix approximation records.

Target-level low-rank output records:

- `ranks`: resolved integer ranks.
- `k_0.95_mean`: target-level mean of `k_0.95`.
- `frobenius_error`: relative Frobenius reconstruction error curve when enabled.
- `spectral_error`: relative spectral reconstruction error curve when enabled.
- `energy_retained`: retained energy curve.

Per-record low-rank output also records `k_0.95` and, when enabled,
`per_row_error`.

With `approximation.low_rank.whiten`, target-level and per-record low-rank output also hold a
`whitening` block (see [analysis.md](analysis.md#whitened-activation-aware-low-rank)):

- `enabled`: whether a whitened curve was computed; when `false`, `reason` says why.
- `source`: calibration data: `queries.Q` (keys, weighted by the queries that read them),
  `attention_probabilities` (values, weighted by their causal attention) or `inputs` (weights,
  weighted by the projection inputs).
- `side`: `right` (columns weighted) or `left` (rows weighted).
- `sample_count` (per record): number of calibration samples (rows of the weighting).
- `calibration_sample` (target level, written by the `run` command): the benchmark sample whose
  forward pass provided the calibration data, with the fields of a sample entry: `sample_id`, `task`,
  `source_index`, `sequence_length`, `token_length_actual`. Activation targets are calibrated by
  the sample that holds them. Weight targets (under `model_level`) are calibrated by the sample
  that captured them: the first one, or the next one if their capture failed. In a run that
  selects only weight targets, the sample is read for calibration only and `sample_id` is `null`.
  Absent when the analysis API is called on bundles without a sample (`analysis.run`).
- `frobenius_error`, `spectral_error`, `energy_retained`: curves in the weighted norm.
- `k_0.95` (per record) / `k_0.95_mean` (target level): weighted 95% energy rank.

Target-level quantization output records:

- `bits`: tested bit widths.
- `scheme`: `affine` or `symmetric`.
- `granularity`: `per_tensor`, `per_row`, `per_col`, or `per_group`.
- `frobenius_error`: relative Frobenius quantization error curve.
- `mse`: mean squared error curve.
- `sqnr_db`: signal-to-quantization-noise ratio in dB.

Per-record quantization output also records `group_size`, `clip_percentile`, and
`scale_count`.

Target-level combined approximation output records:

- `enabled: false` when combined approximation is disabled.
- `budgets_bits_per_value`: configured memory budgets.
- `best_error`: under each budget, the mean over matrices of each matrix's own best
  relative Frobenius error (every matrix at its own operating point; the per-matrix
  choices are in `records[].combined.chosen_rank` / `chosen_bits`).
- `shared`: one operating point for every matrix of the target. Each configuration
  (`rank`, `bits`, or `left_bits`/`right_bits`) evaluated for all matrices becomes an
  aggregate `surface` point with the mean relative `frobenius_error`, the summed
  `total_bits`/`total_bytes`, and `bits_per_value` over all their values; `pareto`,
  `best_error`, `chosen_rank`, `chosen_bits` (and `chosen_left_bits` /
  `chosen_right_bits`), and `budget_selection` are then taken on that surface, so the
  chosen configuration gives the reported error. `matrix_count` is the number of
  matrices. When all matrices share a shape, `shared.best_error` is never below
  `best_error`.

Per-record combined approximation output records:

- `dense_baseline_bits`: 32-bit dense baseline memory.
- `surface`: complete rank-by-bit search surface.
- `pareto`: non-dominated points sorted by memory.
- `budgets_bits_per_value`: configured memory budgets.
- `best_error`: best relative Frobenius error under each budget.
- `chosen_rank`: rank selected under each budget.
- `chosen_bits`: bit width selected under each budget.
- `budget_selection`: full selected point details for each budget.

Each combined surface point records `rank`, `bits`, `frobenius_error`,
`factor_bits`, `scale_zero_point_bits`, `total_bits`, `total_bytes`, and
`bits_per_value`.

Factor options (`approximation.combined.factorization`, `left`, `right`,
`occupied_levels`) and centering add, only when set:

- `factors` (per record, target level and run aggregates): `factorization`
  (`u_sigma` or `sqrt_sigma`), `centered`, `paired_bits` (`true` when neither
  `left` nor `right` sets `bits`: both factors then take each width of
  `approximation.quantization.bits` together), and
  `left` / `right` (`bits`, `scheme`, `granularity`, `group_size`,
  `clip_percentile` of each factor).
- Per surface point, when `left` or `right` sets bit widths (every pair is then
  evaluated): `left_bits` and `right_bits`; `bits` is their common width, or
  `null` when they differ. Budget selections, and the record, add
  `chosen_left_bits` / `chosen_right_bits`.
- `mean_bits` per surface point with `approximation.center: column`: the exact
  column mean (32 bits per column), included in `total_bits`.
- `occupied_levels` per surface point with `occupied_levels: true`: `left` and
  `right` list, for each direction (column of `A`, row of `B`), the number of
  distinct integer codes actually used; `left_entropy_bits` /
  `right_entropy_bits` give the Shannon entropy of those codes.

With `approximation.center: column`, the `low_rank`, `quantization` and
`attention_aware` blocks carry `centered: true`. Their errors are still relative
to the original matrix. A centered `k_0.95` may be 0 when the mean alone keeps
95% of the energy.

Each per-matrix approximation record contains `layer`, `unit`, `axes`,
`low_rank`, `quantization`, and `combined`.

## Attention-Aware Approximation

Attention-aware approximation is attached to `kv_cache.K` and `kv_cache.V`
approximation blocks when `approximation.attention_aware.enabled` is true and
the run includes `queries.Q` plus `kv_cache.K`. Including `kv_cache.V` adds
attention-output error metrics.

The block records:

- `enabled`: whether the calculation ran.
- `reason`: explanation when disabled.
- `has_values`: whether value-cache matrices were available.
- `attention_output_reason` (only when values were available but attention outputs were not
  computed): why, naming the first layer whose attention cannot be recomputed and its feature
  (e.g. attention sinks). Logit errors are still computed.
- `key_space` (only with `key_space: pre`, value `pre`): keys were approximated before
  RoPE and rotated for the logits.
- `centered` (only with `approximation.center: column`): KV matrices were
  approximated around their column mean.
- `attention_model` (only when some layer departs from plain causal attention
  scaled by `1/sqrt(d_head)`): one entry per layer with `layer`, `scaling` (the
  factor applied to `q kᵀ`), `sliding_window` (`W`: query `i` sees keys
  `i - W < j <= i`; `null` for full attention) and `softcap` (`null` without
  logit soft-capping). Attention outputs use them; logit errors compare the raw
  scores `Q Kᵀ` over every query/key pair and do not.
- `low_rank.ranks`: resolved low-rank curve ranks.
- `low_rank.logit_error`: mean relative attention-logit error curve.
- `low_rank.attention_output_error`: mean relative causal attention-output error
  curve, or `null` values when `kv_cache.V` is absent or `attention_output_reason` is set.
- `quantization.bits`: tested quantization bit widths.
- `quantization.logit_error`: mean relative attention-logit error curve.
- `quantization.attention_output_error`: mean relative causal attention-output
  error curve, or `null` values when `kv_cache.V` is absent or `attention_output_reason` is
  set.
- `low_rank.attention_output_error_keys_only`, `low_rank.attention_output_error_values_only`,
  and the same two curves under `quantization` (only with `attention_aware.separate_kv: true`):
  attention-output error with only the keys, or only the values, approximated and the other
  kept exact; `null` values in the same cases as `attention_output_error`.
- `records`: per-layer and per-query-head functional approximation records.

Each attention-aware record contains `layer`, `query_unit`, `kv_unit`,
`low_rank`, and `quantization`.

## Failures

Failures are collected per sample and per target without aborting the run: the
other targets of a sample with a failure are still reported. Each failure entry
records:

- `sample_id`: sample index, or `null` for model-level failures.
- `target`: target name, or `null` when not target-specific.
- `stage`: `extraction`, `analysis`, or `attention_aware` (the joint Q/K/V analysis, with
  `target: null`).
- `error`: error message.

Run-level aggregate failure counts are available in
`aggregates.run_summary.failure_count`, `failed_sample_count`, and related
summary fields.

## Run-Level Aggregates

Activation targets are analyzed once per sample. `aggregates` folds them into
run-level results (static `weights.*` targets are input-independent and stay
once under `model_level`):

- `per_target.<target>`: aggregate over every successful sample.
- `by_sequence_length.<S>`: `sample_count`, `per_target`, and `cross_target`
  for the samples of requested length `S`.
- `by_task.<task>` (runs over several tasks only): the same for the samples of
  each task.
- `cross_target.cluster_label_agreement`: adjusted Rand index between the
  run-level clusters of targets sharing a layer set.
- `analysis_summaries`: per-sample summaries; `run_summary`: sample, failure,
  and matrix counts.

Each target aggregate holds:

- `sample_count`: number of samples aggregated.
- `model_summary.<metric>`: `{mean, std, count}` of the per-sample model means.
- `cross_layer_trends`: `stable_rank`, `effective_entropy`, and
  `energy_rank.<threshold>` as per-layer `{layer, mean, std, count}`.
- `inter_layer_similarity.measures.<measure>`: element-wise `matrix` mean and
  `matrix_std`, `adjacent_curve` and `adjacent_curve_std`, `layers`, and
  `sample_count`; `clustering` is recomputed on the mean matrix of the configured
  clustering measure (`source: "mean similarity matrix"`).
- `approximation`: `low_rank` (by `ranks`, with `k_0.95_mean` and `whitening`
  when applied), `quantization` (by `bits`), `combined` (by
  `budgets_bits_per_value`, with `shared.best_error`), and `attention_aware` curves, each point as
  `{mean, std, count}` lists aligned on the x-axis values.
- `rope_comparison` (when computed): `pre.<metric>` and `post.<metric>` as `{mean, std,
  count}` of the per-sample summary means, `spectrum_relative_change` over the per-sample
  means, and `sample_count`.

Statistics leave out missing and non-finite values (`count` says how many were
used). Curves are aligned on their x-axis because resolved ranks can differ
between sequence lengths.

## Output Verbosity And Sidecars

`output.verbosity` controls retained detail:

- `summary`: removes singular values and singular vectors from per-unit output.
- `spectra`: keeps singular values but removes singular vectors and raw matrices.
- `full`: keeps singular values, singular vectors, and raw matrices.

When `output.save_sidecar_npz` is enabled, large arrays such as singular values,
singular vectors, raw matrices, per-column statistics (`column_stats`), and optional
row/column value-statistic vectors are moved from JSON into `result.npz`. The JSON
stores `*_ref` references that can be loaded with
`tensor_spectra.logging.resolve_array`. Without the sidecar they are written inline as
JSON lists.

`result.json` is written compact (no indentation), which keeps real runs about 2.7 times
smaller; read one with `python -m json.tool result.json` or `jq .`.
