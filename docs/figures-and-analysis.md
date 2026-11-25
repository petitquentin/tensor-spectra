# Building and interpreting TensorSpectra figures

This guide explains how to generate the static figure catalogue, what each panel
contains, and how to turn the plots into defensible conclusions about a model's
matrix populations. For the fields stored in `result.json`, see
[Model analysis output](model-analysis-output.md).

## Quick start

Figures are generated from a completed `result.json`; the model does not need to
be loaded again.

```bash
uv run python -m tensor_spectra figures \
  --input runs/experiment-s128-256/result.json \
  --out figures/experiment-s128-256 \
  --format png
```

With no `--only` option, TensorSpectra attempts to build every applicable entry
in the catalogue:

```text
spectra
singular_values_depth
singular_value_ratio_depth
rank_depth
rank_length
heatmap
norms
inter_layer
approximation
target_comparison
```

Except for `singular_values_depth` and `singular_value_ratio_depth`, the per-target entries are produced once per target. Their filenames have the form
`<target>__<figure>.png`, for example `kv_cache.K__spectra.png`. The cross-target
figure is named `cross_target__target_comparison.png`.

A catalogue entry is skipped with a warning when its required data is not in the
result. This is normal, for example when approximation analysis was disabled or
a static weight target has no sequence-length axis.

## Generate analysis results and figures together

The scripts in `examples/` run the analysis and build figures at the end. Run
them from the repository root:

```bash
bash examples/run_tinyllama_spectra.sh
bash examples/run_llama32_1b_spectra.sh
bash examples/run_llama31_8b_spectra.sh
```

The Qwen presets collect more targets and enable approximation analysis:

```bash
bash examples/run_qwen25_3b_instruct_max_analysis.sh
bash examples/run_qwen25_7b_instruct_max_analysis.sh
```

Model-specific improved presets are available in
[`examples/improved/`](../examples/improved/README.md)
(`bash examples/improved/run.sh <preset>`, e.g. `qwen25_14b`). They include the endpoint and ratio figures by
default and render all preserved length sweeps into each model's figure directory.

Useful environment variables include:

```bash
SEQUENCE_LENGTHS="128,256,512" \
N_SAMPLES=3 \
FIGURES="spectra,rank_depth,rank_length,inter_layer,target_comparison" \
bash examples/run_tinyllama_spectra.sh
```

Each distinct sequence-length list gets its own deterministic suffix. The
example above writes approximately the following layout:

```text
runs/tinyllama-spectra-e2e-s128-256-512/
  resolved-config.yaml
  result.json
  result.npz

figures/tinyllama-spectra-e2e-s128-256-512/
  hidden_states__spectra.png
  kv_cache.K__rank_length.png
  ...

figures/tinyllama-spectra-e2e-combined/
  ...
```

The wrappers set `AGGREGATE_EXISTING=1` by default. The `-combined` directory is
rebuilt from all preserved sequence-length runs with the same base `RUN_NAME`.
This is useful when lengths were analyzed in separate invocations. Set
`AGGREGATE_EXISTING=0` to omit that catalogue.

Other controls are:

- `SKIP_EXISTING=1`: reuse an existing result and rebuild its figures.
- `NO_FIGURES=1`: run the analysis without rendering figures.
- `APPROXIMATION=1`: enable approximation analysis and add its figure in the
  standard TinyLlama/Llama wrappers.
- `FLAT_OUTPUT=1`: disable length-scoped output. This restores the old layout
  and can overwrite a result from another length exploration.
- `FIGURE_DIR`, `OUTPUT_DIR`, and `RUN_NAME`: change the output locations and
  experiment family name.

Do not use `FLAT_OUTPUT=1` for a sequence-length study. When manually rendering
to an output directory, remember that a newly generated file with the same
target, figure name, and format replaces the old one.

## Rebuild or compare figures from saved results

Pass several result files to compare lengths or models without rerunning the
model:

```bash
uv run python -m tensor_spectra figures \
  --input \
    runs/experiment-s128/result.json \
    runs/experiment-s256/result.json \
    runs/experiment-s512/result.json \
  --out figures/experiment-combined \
  --format png
```

An input may also be a directory. Directory discovery is recursive:

```bash
uv run python -m tensor_spectra figures \
  --input runs/experiment-family \
  --out figures/experiment-family
```

Use an explicit file list when a directory contains unrelated experiments. It
avoids accidentally mixing model revisions, datasets, prompts, or analysis
settings.

Render only selected figures and targets with either comma-separated or
space-separated names:

```bash
uv run python -m tensor_spectra figures \
  --input runs/experiment-s128-256-512/result.json \
  --out figures/selected \
  --only spectra,rank_depth,rank_length \
  --targets queries.Q,kv_cache.K,kv_cache.V
```

Additional filters select exact model IDs, sequence lengths, layers, and units:

```bash
uv run python -m tensor_spectra figures \
  --input runs/experiment-s128-256-512/result.json \
  --out figures/selected \
  --models TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --sequence-lengths 128 512 \
  --layers 0 10 21 \
  --units 0 1 2 3
```

Model and target filters must match the identifiers stored in the result. A
render-time filter only selects stored observations; it does not recompute the
spectral, cross-layer, clustering, or approximation analyses. In particular,
layer and unit filters do not reconstruct already aggregated inter-layer or
approximation blocks, so they do not subset those panels. Cross-target ARI is
also read from stored cross-target summaries rather than reclustered after
render-time filtering.

### Output formats

Use PNG for inspection, reports, and notebooks:

```bash
uv run python -m tensor_spectra figures \
  --input runs/experiment/result.json \
  --out figures/png \
  --format png \
  --dpi 300
```

Use PGF for a lightweight, inputable, TeX-engine-independent representation:

```bash
uv run python -m tensor_spectra figures \
  --input runs/experiment/result.json \
  --out paper/figures \
  --format pgf
```

PNG rendering uses a headless backend and fixed TensorSpectra styling and
metadata. The output is deterministic for the same inputs, package versions,
and options. PNG is the faithful format for the full catalogue. The current PGF
writer preserves plotted line paths but does not reproduce raster heatmaps,
filled percentile bands, legends, or all Matplotlib text, so inspect the PNG
before using a PGF export in a paper.

### Python API

The same renderer can be called directly:

```python
from tensor_spectra.viz import ViewFilters, load_results, render_figures

runs = load_results([
    "runs/experiment-s128/result.json",
    "runs/experiment-s256/result.json",
])

paths = render_figures(
    runs,
    "figures/experiment-combined",
    format="png",
    only=["spectra", "rank_length", "target_comparison"],
    filters=ViewFilters(
        targets=frozenset({"queries.Q", "kv_cache.K", "kv_cache.V"}),
    ),
    dpi=300,
    size=(12.0, 7.0),
)
```

## How observations are selected and aggregated

The figures use two different comparison scopes:

- `spectra`, `heatmap`, `norms`, `inter_layer`, and `approximation`
  describe one model/sequence-length condition. They select the longest
  available activation length after filtering and retain its replicate samples.
  Static targets use their single `static` condition. Filter to one model when
  loading a multi-model result set.
- `rank_depth` compares conditions over depth. For each model it displays at
  most three representative lengths: the shortest, middle, and longest.
- `rank_length` and `target_comparison` use all selected lengths and are the
  main length-scaling views.

Lines generally show medians and shaded regions show 10th–90th percentile
dispersion. The population behind a band depends on the figure and can include
units, layers, and replicate samples; the relevant section below states the
aggregation axis. These bands are descriptive distributions, not error bars or
confidence intervals.

## Spectral quantities used by the plots

Let a matrix be $A \in \mathbb{R}^{R \times C}$, let
$m = \min(R,C)$, and order its singular values as
$\sigma_1 \geq \sigma_2 \geq \cdots \geq \sigma_m \geq 0$.

- **Normalized singular value:** $\sigma_i / \sigma_1$. This describes shape,
  not absolute matrix scale.
- **Cumulative squared energy:**
  $E(k)=\sum_{i=1}^{k}\sigma_i^2 / \sum_{i=1}^{m}\sigma_i^2$.
- **95%-energy rank:** the smallest $k$ for which $E(k) \geq 0.95$.
- **Stable rank:**
  $\lVert A\rVert_F^2 / \lVert A\rVert_2^2
  = \sum_i\sigma_i^2 / \sigma_1^2$. It is a continuous measure of how broadly
  energy is distributed.
- **Entropy effective rank:**
  $\exp(-\sum_i p_i\log p_i)$, where
  $p_i=\sigma_i/\sum_j\sigma_j$. It measures how many singular directions
  meaningfully participate.
- **Rank fraction:** effective or energy rank divided by $m$. Fractions make
  differently shaped matrices more comparable.
- **Condition number:** $\sigma_1/\sigma_r$, using the smallest retained
  nonzero singular value. Large values indicate a long weak tail and greater
  numerical sensitivity.
- **Power-law decay exponent:** the fitted relation
  $\sigma_i \approx c i^{-\alpha}$. A larger positive $\alpha$ means a
  steeper fitted decay. The accompanying $R^2$ says whether that model is a
  reasonable description over the configured fit interval.

Effective rank, stable rank, and 95%-energy rank answer related but different
questions. Agreement among them is stronger evidence than any single metric.

## Figure catalogue

| Figure name | Output | Main question | Required stored analysis |
| --- | --- | --- | --- |
| `spectra` | Per target | How quickly does the spectrum decay, and how concentrated is its energy? | Stored singular values (`spectra` or `full` output verbosity) |
| `rank_depth` | Per target | Where does intrinsic dimensionality change with depth? | Rank summaries; per-unit data gives dispersion bands |
| `rank_length` | Per activation target | Does dimensionality grow or saturate as context length increases? | At least one dynamic sequence length; several lengths for a trend |
| `heatmap` | Per target | Which layers and units are exceptional? | Per-unit metrics (`analysis.granularity: per_unit`) |
| `norms` | Per target | Are energy and outliers concentrated in particular rows or columns? | Row/column norm analysis enabled |
| `inter_layer` | Per target | Which layers have similar representations, subspaces, or spectra? | `cross_layer.enabled: true` and at least one successful measure |
| `approximation` | Per target | What fidelity is retained under low rank, quantization, or both? | `approximation.enabled: true` |
| `target_comparison` | One cross-target file | Do Q, K, and V scale or form depth phases differently? | At least two of `queries.Q`, `kv_cache.K`, and `kv_cache.V` |

## `spectra`: normalized spectral shape

This figure uses one explicit model/length condition. By default, it selects the
longest available activation sequence length and states the selection in the
title. Static weights are labeled `static`. Replicate samples from the selected
condition are retained. If results for several models are loaded, this remains a
single-condition plot; use `--models` to choose the intended model instead of
using it as a model-comparison figure.

Observed layers are split into early, middle, and late thirds. Within each
third, spectra are interpolated onto a normalized rank axis and summarized over
the available layer/unit/sample matrices. The line is the median and the shaded
region is the 10th–90th percentile range.

The left panel shows normalized singular values on log-log axes. For a
power-law decay configuration, the legend also reports median $\alpha$ and
$R^2$, and the dashed line shows the fitted decay. Read it as follows:

- A steep drop and small tail suggest a low-dimensional or compressible matrix
  population.
- A shallow curve with a substantial tail suggests broadly distributed
  directions and a greater rank requirement.
- A separation between early, middle, and late curves indicates that spectral
  geometry evolves with depth.
- A wide band means that units, layers within the phase, or replicate samples
  are heterogeneous. Inspect `heatmap` before treating the median as typical.
- A large $\alpha$ is meaningful as a power-law statement only when $R^2$
  is reasonably high and the configured fit interval is appropriate.

The right panel shows cumulative squared energy against retained rank fraction:

- A curve that reaches 0.95 near the left edge means that a small fraction of
  singular directions retains most Frobenius energy.
- A nearly diagonal or slowly rising curve means that energy is diffuse.
- Compare phases at a fixed energy threshold, not only by visual steepness.

Because every spectrum is divided by its leading singular value, this figure
does not compare absolute norms. Use `norms` for scale and outlier information.

## `singular_values_depth`: largest and smallest singular values across layers

This figure follows [the reference plot](image.png): Layer ID on the horizontal
axis, raw singular value on a logarithmic vertical axis, red for the largest
singular value and blue for the smallest. Each line is the median across units
and replicate samples at that layer; faint dots show the individual values.
Values are not normalized. Exact zeros are retained using a symmetric log scale.

Every available model and sequence length gets a separate file, including lengths
omitted by the representative-length selection in `rank_depth`. For example:
`kv_cache.K__singular_values_depth__org_model__s512.png`. Static targets use
`__static` in place of the sequence-length suffix. Missing layers have no points.

```bash
uv run python -m tensor_spectra figures \
  --input runs/experiment-s128-256-512/result.json \
  --out figures/per-layer-svd \
  --only singular_values_depth \
  --targets kv_cache.K,kv_cache.V
```

Use output verbosity `spectra` or `full` and retain any NPZ sidecar. The smallest
value is the actual last value of the full spectrum, including zero; it is not
the smallest positive value after rank thresholding. Truncated top-k spectra
contribute only to the largest-value curve, with a warning that their true
minimum is unavailable. When mixing full and truncated results, the two curves
can therefore summarize different matrix populations.

## `singular_value_ratio_depth`: largest-to-smallest ratio across layers

This plots $\sigma_{\max}/\sigma_{\min}$ against Layer ID on a log scale,
with one file per target, model, and sequence length, using the same suffixes as
`singular_values_depth`. Each ratio is computed within an individual matrix
before taking the per-layer median across units and samples. The curve is not
the ratio of the two median curves in `singular_values_depth`.

Faint dots show individual finite ratios. A red triangle at the top flags a layer
with any infinite ratio (zero smallest singular value); the triangle's vertical
position is a flag, not a finite ratio. Infinite values remain in the median
calculation and produce a gap if the median is infinite. All-zero matrices are
also marked as singular with an infinite ratio. Truncated spectra are excluded.
This uses raw saved singular values, so it can differ from the thresholded
condition number in `rank_depth`.

```bash
uv run python -m tensor_spectra figures \
  --input runs/experiment/result.json \
  --out figures/per-layer-svd \
  --only singular_values_depth,singular_value_ratio_depth
```

## `rank_depth`: rank and conditioning through the network

This four-panel figure plots layer on the horizontal axis. Each line represents
a model/sequence-length condition. When many lengths are loaded, the plot keeps
the shortest, middle, and longest length per model to remain readable. At each
layer the line is the median and the band is the 10th–90th percentile range over
available units and samples.

The panels are:

1. **Effective-rank fraction.** Low values mean only a small part of the maximum
   matrix rank participates appreciably.
2. **95%-energy-rank fraction.** Low values mean most squared energy can be
   retained with a small relative rank.
3. **Stable rank.** Higher values indicate energy spread across more strong
   singular directions. This panel is not divided by maximum rank.
4. **Condition number.** The vertical axis is logarithmic. Spikes identify
   layers with especially weak spectral tails or numerical sensitivity.

Look for smooth trends, abrupt transitions, and repeated peaks across sequence
lengths. A transition is more credible if effective rank, energy rank, and
stable rank move coherently. A condition-number spike alone can be caused by a
single tiny singular value and does not necessarily imply useful low-rank
structure.

## `rank_length`: dimensionality versus context length

This figure aggregates each model and sequence length over layers, units, and
replicate samples. Its three panels show effective-rank fraction,
95%-energy-rank fraction, and stable rank. Sequence length uses a logarithmic
horizontal axis.

Use a combined result set with multiple lengths for this plot. A catalogue
built from a single-length run can only display one point. The example wrappers'
`-combined` output is the simplest way to obtain a true sweep after running
lengths separately.

Interpret common shapes carefully:

- A plateau suggests dimensionality saturation over the measured range.
- Continued growth in stable rank suggests that longer contexts activate more
  energetic directions.
- A falling rank fraction does not necessarily mean that absolute rank fell.
  The maximum possible rank can increase with sequence length; check stable
  rank and the matrix shapes alongside the fraction.
- Different trends for K and V can imply different compression budgets, but
  the approximation figure should validate the operational error.

Static weight targets have no sequence-length axis and therefore do not produce
a meaningful `rank_length` figure.

## `heatmap`: layer-by-unit localization

This figure selects one model/length condition using the same rule as
`spectra`, then averages replicate values at every layer/unit coordinate. Rows
are layers and columns are units, usually attention heads for per-head targets.

Its six panels are:

1. effective-rank fraction;
2. 95%-energy-rank fraction;
3. stable rank;
4. base-10 logarithm of the condition number;
5. power-law spectral-decay exponent $\alpha$;
6. decay-fit $R^2$.

Read vertical bands as units that behave unusually across many layers, and
horizontal bands as depth-localized transitions affecting many units. Isolated
cells indicate local specialists or possible numerical/data outliers. Always
read the $\alpha$ panel together with $R^2$: extreme fitted exponents in
low-$R^2$ cells are not reliable evidence of a power law.

Color scales are panel-specific. Color equality across two different panels
does not imply numerical equality. If the configured decay model is
`exponential`, the alpha panel may be unavailable because the stored coefficient
is `beta` rather than `alpha`.

## `norms`: scale, tails, and outlier channels

The first panel summarizes row $\ell_2$ norms over depth; the second does the
same for column norms. Each contains the median, 99th percentile, and maximum
norm. Axis names come from the target metadata—for example tokens/channels for
activations and output/input dimensions for weights.

The third panel shows row and column `p99 / median` ratios. A value near one
means a relatively uniform norm distribution; a large value means a heavy
upper tail. Its secondary axis shows the fraction of columns classified as
outliers. A column is an outlier when its norm exceeds
`Q3 + 1.5 * (Q3 - Q1)` within that matrix.

Useful interpretations include:

- Large column tail ratios or outlier fractions indicate channel-wise scale
  concentration and can make coarse per-tensor quantization fragile.
- Large row tails in activation matrices can identify a small subset of tokens
  carrying disproportionate energy.
- A depth-localized maximum spike should be checked in the heatmap and across
  samples; a single extreme matrix can move the maximum without shifting the
  median.

Norm concentration is not the same as spectral low rank. Use the spectra and
rank figures to test whether concentrated scale also corresponds to
low-dimensional structure.

## `inter_layer`: geometry and depth phases

The top row contains up to the first three successful configured similarity
measures. Every matrix compares layer with layer and uses a 0–1 similarity
scale: brighter/high-valued blocks mean more similar layers. The supported
measures have different invariances:

- **CKA** compares centered activation representations sharing a token/sample
  axis. It is not defined for static weight targets.
- **Principal angles** compare leading subspaces. For activations this is the
  token-side subspace; for weights the shared input or output side is used.
- **Spectral divergence** compares normalized singular-value distributions. It
  can find similar spectral shapes even when singular vectors differ.
- **Procrustes** compares shape-matched matrices after optimal orthogonal
  alignment.
- **Raw** compares shape-matched matrices using relative Frobenius distance.

The lower-left panel shows adjacent-layer similarity. Dips mark candidate
transition boundaries; sustained high values identify gradual evolution. The
middle panel is the agglomerative dendrogram built from the configured
clustering measure. The lower-right panel assigns a depth-cluster label to each
layer and reports the silhouette score when available.

Strong evidence for a depth phase consists of a block in more than one
similarity matrix, an adjacent-layer dip at its boundary, and a stable cluster
assignment across samples and lengths. A high spectral similarity with low CKA
means the layers have similar singular-value shapes but different
representational geometry; that distinction is often scientifically useful.

Similarity matrices are averaged over replicate samples when shapes agree. The
dendrogram and cluster labels come from a representative stored block, which is
marked in the figure when multiple replicates exist. Treat cluster numbers
as arbitrary labels, not an ordering or performance score.

## `approximation`: reconstruction and compression fidelity

This figure selects one model/length condition and averages compatible curves
over its matrices and replicate samples.

The four panels are:

1. **Low-rank reconstruction.** Relative Frobenius error, relative spectral
   error, and retained energy versus rank. Prefer the smallest rank meeting a
   predeclared error or energy threshold.
2. **Quantization.** Relative Frobenius error versus bit width, with SQNR in dB
   on the secondary axis when available. Lower error and higher SQNR are better.
3. **Low-rank + quantization Pareto frontier.** Error versus effective bits per
   original matrix value, including scale/zero-point overhead. Points toward the
   lower left offer better memory/error trade-offs. Grey lines show individual
   matrices; the emphasized curve shows the mean budget optimum.
4. **Attention-aware sensitivity.** When enabled, this shows relative attention
   logit and output errors for low-rank and quantized K/V approximations.

Matrix reconstruction error is only a proxy for model behavior. For KV-cache
claims, prefer configurations with attention-aware analysis and require low
logit/output error as well as low Frobenius error. Ultimately, validate a chosen
compression point on downstream task or perplexity metrics outside this figure.

The attention-aware panel requires `queries.Q` and `kv_cache.K`; attention
output error also requires `kv_cache.V`. The combined Pareto panel requires
`approximation.combined.enabled: true`.

## `target_comparison`: Q/K/V scaling and phase agreement

This single cross-target figure is generated when at least two of `queries.Q`,
`kv_cache.K`, and `kv_cache.V` are present. The first three panels compare their
effective-rank fraction, 95%-energy-rank fraction, and stable rank as sequence
length changes. Lines are medians and bands are 10th–90th percentile ranges over
layers, units, and samples.

The fourth panel reports the adjusted Rand index (ARI) between depth-cluster
assignments for target pairs:

- ARI near 1 means the two targets partition layers into very similar phases.
- ARI near 0 is agreement close to chance.
- Negative ARI indicates less agreement than expected by chance.

Rank curves answer whether Q, K, and V have similar dimensional scaling; ARI
answers whether their depth transitions align. These are independent questions.
For example, K and V can have comparable ranks while changing phase at different
layers.

ARI is available only when cross-layer clustering was computed and compatible
labels were stored. Compare ARI over several lengths and samples rather than
interpreting one value as a stable architectural property.

## A recommended analysis workflow

1. **Verify comparability.** Check model ID and revision, target semantics, RoPE
   setting, GQA expansion, matrix axes and shapes, data task, sample count,
   dtype, and SVD mode. Do not pool runs that differ unintentionally.
2. **Start with `spectra`.** Establish whether energy is concentrated and whether
   the shape changes between early, middle, and late depth.
3. **Use `rank_depth`.** Locate transitions and determine whether several rank
   metrics agree.
4. **Use `rank_length`.** Test whether the observation persists or saturates as
   context grows. A conclusion based on one length is not a length-scaling
   conclusion.
5. **Localize with `heatmap` and `norms`.** Identify which layers/units drive the
   aggregate, and check for scale or outlier effects.
6. **Inspect `inter_layer`.** Separate similarity of representation, subspace,
   and spectral shape; look for robust depth phases.
7. **Validate compression with `approximation`.** Choose ranks or bit widths from
   measured error curves, not from effective rank alone.
8. **Compare Q/K/V.** Use `target_comparison` to decide whether targets need
   separate budgets or share depth partitions.
9. **Repeat across samples and seeds.** Prefer patterns whose medians and
   10th–90th percentile bands are stable. Report sample counts with conclusions.

### Evidence patterns worth reporting

A low-rank-compressibility claim is strongest when all of the following hold:

- the normalized spectrum decays quickly;
- the 95%-energy-rank fraction is low;
- effective and stable rank support the same conclusion;
- low-rank reconstruction error is acceptable at the proposed rank;
- the pattern survives across layers, samples, and relevant sequence lengths;
- functional error is acceptable for attention-sensitive tensors.

A depth-transition claim is strongest when it appears as a change in rank
profiles, a horizontal heatmap boundary, an adjacent-layer similarity dip, and
a stable inter-layer cluster boundary.

A quantization-risk claim is strongest when large norm-tail/outlier statistics
coincide with poor low-bit reconstruction or functional error. This can motivate
per-column or grouped quantization rather than a single global scale.

## Important caveats

- **Normalized plots hide scale.** Two matrices can have the same normalized
  spectrum and very different norms.
- **Rank fractions depend on matrix capacity.** Always inspect matrix shapes when
  comparing targets or lengths.
- **Truncated spectra give partial metrics.** With randomized top-k SVD,
  effective/stable ranks are partial lower bounds, energy ranks use top-k
  normalization, the condition number is a lower bound, and decay is a partial
  top-k fit. Check `metric_status` in `result.json` before making absolute
  claims.
- **Bands are population dispersion, not confidence intervals.** They summarize
  the 10th–90th percentiles of available matrices; they do not quantify
  uncertainty of a population estimator.
- **Aggregation does not control confounders.** Combining JSON files pools
  matching model/length labels even if prompts, tasks, revisions, seeds, or
  analysis settings differ. Verify provenance first.
- **Static and activation targets have different semantics.** Weight axes refer
  to input/output dimensions; activation axes usually refer to tokens/channels.
- **Spectral evidence is descriptive.** It does not by itself establish causal
  importance, downstream quality, or safe deploy-time compression.

## Troubleshooting missing figures

If a figure is skipped, check the warning and then verify:

- `spectra`: output verbosity was `spectra` or `full`, and any `result.npz`
  sidecar is still accessible beside the JSON.
- `rank_length`: activation results contain the requested sequence lengths; use
  combined inputs to obtain more than one point.
- `heatmap`: analysis granularity was `per_unit` and the target exposes units.
- `norms`: `analysis.per_row_norms` or `analysis.per_col_norms` was enabled.
- `inter_layer`: `cross_layer.enabled` was true and the selected measure was
  valid for the target and matrix shapes.
- `approximation`: `approximation.enabled` was true for the target.
- `target_comparison`: at least two supported Q/K/V targets survived extraction
  and analysis.
- filtered output: target and model spellings match `result.json`, and the
  requested lengths/layers/units actually exist.

The result loader validates every JSON before rendering. A validation error
usually means the wrong JSON was selected or the result was produced by an
incompatible schema version. A missing sidecar affects figures that resolve
stored arrays, but summary-based figures can still be generated.
