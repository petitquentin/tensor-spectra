# Figures and interactive explorer

Both read saved result files only (no model). Panel-by-panel interpretation is in [figures-and-analysis.md](figures-and-analysis.md).

## Static figures

`python -m tensor_spectra figures` renders schema-valid result files without loading models. The catalogue is designed around
scientific comparisons rather than individual matrix traces:

For generation commands, panel-by-panel definitions, interpretation guidance, and caveats, see
[`docs/figures-and-analysis.md`](figures-and-analysis.md).

- normalized spectral envelopes for early/middle/late depth, with 10–90% bands and fitted-decay
  annotations;
- normalized effective/energy rank, stable rank, and condition-number profiles over depth and
  sequence length, including head/sample dispersion;
- condition-specific layer-by-unit maps for rank, conditioning, and decay diagnostics;
- row/column norm tails and outlier-channel fractions;
- CKA, principal-angle, and spectral-divergence matrices with adjacent-layer curves, a dendrogram,
  and depth-cluster labels;
- reconstruction, quantization, memory-Pareto, and attention-aware functional-error panels;
- one cross-target `target_comparison` figure for Q/K/V rank scaling and cluster agreement.

Plots that require a single matrix population select the longest requested model/length condition
and state it in the title; they never silently pool different sequence lengths. Use
`--sequence-lengths` or `figures.filters.sequence_lengths` to choose another condition.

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

To plot the largest and smallest singular values against Layer ID, as in
[`image.png`](image.png), run:

```bash
uv run python -m tensor_spectra figures \
  --input runs/experiment/result.json \
  --out figures/per-layer-svd \
  --only singular_values_depth,singular_value_ratio_depth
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
