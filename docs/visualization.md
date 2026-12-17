# Figures and interactive explorer

Both read saved result files only (no model). Panel-by-panel interpretation is in [figures-and-analysis.md](figures-and-analysis.md).

## Static figures

`python -m tensor_spectra figures` renders schema-valid result files without loading models. The catalogue is designed around
scientific comparisons rather than individual matrix traces:

For generation commands, panel-by-panel definitions, interpretation guidance, and caveats, see
[`docs/figures-and-analysis.md`](figures-and-analysis.md).

- normalized spectral envelopes for early/middle/late depth, with 10–90% bands and fitted-decay
  annotations;
- any stored metric (σ_k, κ, offset diagnostics, centered-spectrum ranks) against layer or relative
  depth, several models overlaid, with mean and min-max bands over prompts; per-layer spectra;
  both also as pgfplots data tables;
- normalized effective/energy rank, stable rank, and condition-number profiles over depth and
  sequence length, including head/sample dispersion;
- condition-specific layer-by-unit maps for rank, conditioning, and decay diagnostics;
- row/column norm tails and outlier-channel fractions;
- CKA, principal-angle, and spectral-divergence matrices with adjacent-layer curves, a dendrogram,
  and depth-cluster labels;
- reconstruction (with the whitened curve when `approximation.low_rank.whiten` is on),
  quantization, memory-Pareto, and attention-aware functional-error panels; the last two are
  drawn only when the run computed them (`approximation.combined`,
  `approximation.attention_aware`);
- occupied quantization levels and code entropy per direction of the combined low-rank factors
  (`occupied_levels`), also as a pgfplots data table;
- pre- vs post-RoPE spectral metrics of keys and queries against depth (`rope_comparison`), also
  as a pgfplots data table;
- one cross-target `target_comparison` figure for Q/K/V rank scaling and cluster agreement.

Plots that require a single matrix population select the longest requested model/length condition
and state it in the title; they never silently pool different sequence lengths. Use
`--sequence-lengths` (`ViewFilters(sequence_lengths=...)` from Python) to choose another condition.

```bash
uv run python -m tensor_spectra figures \
  --input runs/experiment/result.json \
  --format png \
  --out figures
```

Inputs may be individual JSON files or directories. Figures can be narrowed by catalogue entry and
by target, model, sequence length, layer, or unit:

```bash
uv run python -m tensor_spectra figures \
  --input runs/ \
  --format pgf \
  --out paper/figures \
  --only inter_layer,approximation,target_comparison \
  --targets queries.Q,kv_cache.K,kv_cache.V \
  --sequence-lengths 4096 16384
```

### Any metric against depth, several models, pgfplots tables

`metric_depth` draws chosen metrics against depth, one panel per metric and one line per
model/length condition: the mean over units and samples (prompts), with a min-max band
(`--band quantile` for 10-90%). A metric is a dotted path into a unit result:

- `singular_values.<k>`: σ_k (1-based); `centered_spectrum.singular_values.<k>` for the column-centered
  spectrum (`analysis.offset.centered_spectrum`);
- any stored scalar, e.g. `sigma_ratios.10` (κ = σ₁/σ₁₀ with `analysis.sigma_ratios: [10]`),
  `offset.cos_u1_ones`, `offset.bias.to_sigma1`, `offset.mean_to_sigma1`,
  `centered_spectrum.sigma_ratios.10`, `energy_rank.0.95`, `centered_spectrum.energy_rank.0.99`,
  `rank.effective_entropy`.

The default is `singular_values.1`. `--depth relative` puts every layer at the mean of its source
decoder layers divided by the model's last layer index, in [0, 1], so models of different depths
share one axis. With `analysis.compose: layer_group`, the axis reads "Layer group" and its ticks
name the source layers (`0-3`). `layer_spectra` draws the mean σ_i of every layer (or layer group)
for one condition, colored by depth, beside the centered spectrum when it was stored.

```bash
uv run python -m tensor_spectra figures \
  --input runs/qwen25-7b runs/llama31-8b runs/qwen3-8b \
  --out figures/kappa \
  --only metric_depth \
  --targets kv_cache.K \
  --metrics singular_values.1 singular_values.10 sigma_ratios.10 centered_spectrum.sigma_ratios.10 \
  --depth relative
```

`--format dat` writes the data of `metric_depth`, `layer_spectra`, `occupied_levels` and
`rope_comparison` (see below) instead of drawing it:
whitespace-separated tables with a header row, one file per target and model/length condition,
for `\addplot table` in pgfplots (`%` lines are comments; missing values are `nan`):

- `<target>__metric_depth__<model>__s<length>.dat`: columns `layer`, `depth` (relative),
  `first_layer`, `last_layer`, then `<metric>_{mean,median,min,max,q10,q90,count}` per metric,
  with every non-alphanumeric run of the path replaced by `_` (`sigma_ratios_10_mean`);
- `<target>__layer_spectra__<model>__s<length>.dat` (and `layer_spectra_centered`): column
  `index`, then `l<layer>_{mean,median,min,max}` per layer.
- `<target>__occupied_levels__<model>__s<length>.dat`: column `direction`, then
  `<side>_b<bits>_{levels,entropy}_{mean,min,max}` and `<side>_b<bits>_count` per factor side
  (`left`, `right`) and bit width; the `%` header names the rank.
- `<target>__rope_comparison__<model>__s<length>.dat`: the columns of `metric_depth`, for the
  metrics `pre.<metric>`, `post.<metric>` and `spectrum_relative_change`
  (`pre_rank_stable_mean`, `post_sigma_ratios_10_max`); the `%` header lists them.

```latex
% \usepgfplotslibrary{fillbetween}
\pgfplotstableread{kv_cache.K__metric_depth__Qwen_Qwen2.5-7B__s16384.dat}\qwen
\addplot[name path=hi, draw=none, forget plot] table[x=depth, y=sigma_ratios_10_max] {\qwen};
\addplot[name path=lo, draw=none, forget plot] table[x=depth, y=sigma_ratios_10_min] {\qwen};
\addplot[fill opacity=0.2, forget plot] fill between[of=hi and lo];
\addplot table[x=depth, y=sigma_ratios_10_mean] {\qwen};
```

### Occupied quantization levels per direction

`occupied_levels` reads the combined approximation with
`approximation.combined.occupied_levels: true`, which counts, for each direction of the
quantized factors (column `i` of `A`, row `i` of `B`), how many of the `2^b` integer codes its
values actually use and the Shannon entropy of those codes. The figure draws, for one
model/length condition and at the largest rank of the combined surface (every direction), the
mean over matrices (layers, units, samples) with a min-max band: occupied levels on top, entropy
below, the left factor `A` on the left and the right factor `B` on the right, one line per bit
width and a dashed line at `2^b` levels (`b` bits). `--layers` and `--units` restrict the
matrices. A direction that uses few levels at a given width wastes bits: its scale is set by a
few outliers, or its values are nearly constant.

```yaml
approximation:
  enabled: true
  quantization: {bits: [2, 4, 8]}
  combined:
    enabled: true
    left:  {granularity: per_col}   # one scale per direction of A
    right: {granularity: per_row}   # one scale per direction of B
    occupied_levels: true
```

```bash
uv run python -m tensor_spectra figures --input runs/e8/result.json --out figures/e8 \
  --only occupied_levels --targets kv_cache.K
```

### Pre- vs post-RoPE spectra of keys and queries

`rope_comparison` draws the `rope_comparison` block that `kv_cache.K` and `queries.Q` carry
when they are captured before RoPE with `analysis.rope_comparison: true` (see
[analysis.md](analysis.md#attention-aware-approximation-and-rope-comparison)): the same matrices
are analyzed before and after the model's rotation. For one model/length condition, one panel
per metric against depth: σ₁, stable rank, effective rank, κ = σ₁/σ_min, each energy rank and
each σ₁/σ_k of `analysis.sigma_ratios`, with the pre-RoPE mean dashed and the post-RoPE mean
solid (min-max bands over heads and samples), then the relative change of the singular values
`‖s_post − s_pre‖ / ‖s_pre‖`. The Frobenius norm is not drawn: RoPE rotates each token row, so
it is the same on both sides. `--layers` and `--units` restrict the records; layers composed
with `analysis.compose` keep their group ticks. Targets other than keys and queries are left
out without a warning.

```yaml
targets:
  selected: [kv_cache.K, queries.Q]
  kv_cache: {source: hooks, rope: pre}
  queries: {rope: pre}
analysis:
  rope_comparison: true
  sigma_ratios: [10]
```

```bash
uv run python -m tensor_spectra figures --input runs/rope/result.json --out figures/rope \
  --only rope_comparison
```

### Largest and smallest singular values per layer

To plot the largest and smallest singular values against the layer, as in
[`image.png`](image.png), run:

```bash
uv run python -m tensor_spectra figures \
  --input runs/experiment/result.json \
  --out figures/per-layer-svd \
  --only singular_values_depth,condition_number_depth
```

This writes endpoint and largest-to-smallest ratio plots per target, model, and
sequence length, with median curves
and individual unit/sample points. It requires saved spectra (`spectra` or `full`
verbosity). Full spectra supply the true minimum, including zeros; truncated
top-k spectra supply only the largest value. See the
[figure guide](figures-and-analysis.md) for details.

PNG output uses the headless Agg backend with fixed metadata and styling. PGF output is Matplotlib's
own PGF rendering of the same figure (lines, bars, legends, ticks, and text, with heatmap rasters
written next to it as `<figure>-img<N>.png` at the requested DPI), so no TeX installation is needed
to produce it: text is measured with Matplotlib's Agg engine, which already laid the figure out, and
LaTeX specials in labels are escaped outside `$...$` math. Include a figure with
`\usepackage{pgf}` and `\input{<figure>.pgf}` from the directory that holds its images (or with
the `import` package). Output is byte-deterministic. Missing spectra or sidecars emit a warning and
skip only the affected figure; summary and aggregate figures continue rendering.

## Full analysis

`python -m tensor_spectra full` analyzes one model with every analysis TensorSpectra offers and
renders the whole catalogue into one folder. Some analyses cannot share a run, so it performs up
to four ordinary runs (each a `result.json` you can reuse with `figures` or `explore`):

| Run | Targets | What it adds |
|---|---|---|
| `main` | every supported target, per head, post-RoPE | spectra, σ₁/σ_k (k = 2, 10, 32, 128), offset diagnostics and centered spectra, five cross-layer measures, low-rank / quantization / combined curves with occupied levels, whitened low rank, attention-aware errors |
| `pre_rope` | `kv_cache.K`, `kv_cache.V`, `queries.Q` captured before RoPE | pre- vs post-RoPE spectra (`rope_comparison` figure and table), attention-aware errors of keys approximated before rotation |
| `layer` | K, V, Q, heads of a layer side by side | the same per-layer (`analysis.compose: layer`) |
| `layer_group` | K, V, Q, groups of 4 layers | the same per group of layers (skipped below 8 layers) |

Target support is checked on a weightless skeleton of the model (only its `config.json` is
fetched): unsupported targets are dropped from a run, with the reason, and a run left without
the targets it needs is skipped. `attention_probs` is dropped when a sequence length exceeds
`targets.attention_probs.max_sequence_length` (4096). The defaults are two synthetic prompts
of 256 and 1024 tokens; outputs keep singular values (`spectra` verbosity) with NPZ sidecars.

```bash
python -m tensor_spectra full --model Qwen/Qwen2.5-3B-Instruct --out full/qwen25-3b \
  --sequence-lengths 512 2048 --n-samples 3 --model.dtype float32 --model.device_map cuda
python -m tensor_spectra full --model Qwen/Qwen2.5-3B-Instruct --out full/qwen25-3b --dry-run
```

Output layout:

```text
<out>/index.html            gallery of every figure, by run and figure family; run table
<out>/summary.json          runs, targets kept/dropped, figure and table paths, skipped figures
<out>/configs/<run>.yaml    full configuration of each run
<out>/runs/<run>/result.json (+ result.npz)
<out>/figures/<run>/<figure>/<target>__<figure>[__<model>__s<length>].png
<out>/figures/<run>/metric_depth/<family>/...   one figure per metric family and target
<out>/tables/<run>/*.dat    pgfplots tables (metric_depth with every metric, layer_spectra,
                            occupied_levels, rope_comparison)
```

`metric_depth` is drawn once per metric family (`viz.report.METRIC_FAMILIES`): `singular_values`
(σ₁, σ₂, σ₁₀, σ₃₂), `conditioning` (κ, σ₁/σ_k), `rank` (stable, entropy, energy and numerical
ranks), `norms` (spectral, Frobenius, nuclear, coherence), `decay` (power-law α, R²), `offset`
(mean and bias diagnostics) and `centered_spectrum` (column-centered spectrum). Paths a target
does not store are left out of its panels; figures with no data are listed under "skipped" in the index.

Options: `--runs main,layer` selects runs, `--targets kv_cache.K queries.Q` restricts every
run, `--pgf` also writes PGF figures, `--dpi` sets PNG resolution (150). Any `--dotted.path
VALUE` override is applied to every run after the full-analysis settings (e.g.
`--data.benchmark ruler --data.task niah_single_1`); restrict targets with `--targets`, not
`--targets.selected`. `--resume` and `--skip-existing` behave as for `run`, per run;
`--figures-only --out <out>` re-renders the figures and index from the results already there,
without the model. A run that fails is reported in the index and the others still run; the
command then exits with status 2.

## Interactive web explorer

`python -m tensor_spectra explore` starts a local Plotly Dash explorer backed by the same pure selectors as the static
figures. Launch it with optional initial results (files or directories; several are overlaid):

```bash
uv run python -m tensor_spectra explore \
  --input runs/baseline/result.json runs/whitened/ \
  --port 8050
```

Open `http://127.0.0.1:8050` in a browser. More results can be added later through the path field
(comma-separated paths or directories) or the upload control (several files at once); **Clear**
removes them all. Loading by path allows the server to resolve adjacent NPZ sidecars; an uploaded
result has no sidecar, so its spectra view is not offered, but every aggregate view works. Prefer
paths for large results: an upload goes through the browser as base64. Sidecar arrays are read on
demand (only the spectra a view draws), and an opened sidecar stays open, so switching views on a
40 MB result with an 11k-array sidecar takes milliseconds.

The explorer offers reactive run, target, view, metric, sequence-length, layer, unit, and
visible-series controls. It covers spectra, depth/length rank plots, heatmaps, norms, inter-layer
structure, and approximation curves (including the whitened low-rank curve when a run computed it;
SQNR, in dB, has its own axis on the right of the quantization panel).

**View presets.** **Save view preset** downloads the current targets, view, metric, filters, and
visible series as a small JSON file; **Load view preset** applies one to whatever results are
loaded. Filters that selected every value are saved as `null` and mean "all" when loaded, so a
preset made on one model applies to a model with more layers. Targets, views, layers, or units
that the loaded results lack are dropped and listed in the status line:

```json
{
  "tensor_spectra_view_preset": 1,
  "targets": ["kv_cache.K"],
  "view": "approximation",
  "metric": "effective_rank",
  "sequence_lengths": null,
  "layers": [0, 8, 15],
  "units": null,
  "visible_series": ["frobenius_error", "sqnr_db"]
}
```

**Overlays.** Selecting several targets, several runs, or both draws every (run, target) pair in the
same view, one color per pair, labelled `run · target` in the legend (run names that collide are
numbered). Curves (spectra, rank vs depth or length, norms, approximation) are superposed; heatmaps
and similarity matrices cannot be, so they get one panel per pair with a shared color scale, and the
adjacent-layer similarity curves are superposed below them.

**Export.** PNG and SVG are produced by the browser. PDF is rendered on the server from the same
figure with Kaleido, an optional dependency that drives a local Chrome or Chromium:

```bash
pip install 'tensor-spectra[pdf]'   # then, without Chrome or Chromium: plotly_get_chrome
```

Without it, choosing PDF reports what to install instead of failing. Loaded results stay in the
server's memory (the browser only holds their keys) and view state does not use browser storage.

Use `--host 0.0.0.0` only when intentionally exposing the explorer beyond the local machine.
