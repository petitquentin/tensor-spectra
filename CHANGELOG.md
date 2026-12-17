# Changelog

All notable changes to TensorSpectra are listed here. Versions follow
[semantic versioning](https://semver.org/): since 1.0, configuration options, result fields, CLI
and figure names, and public import paths are renamed or removed only in a major version; minor
versions add, patch versions fix. Before 1.0, a minor version could change them, and every such
change is listed under **Changed** or **Removed**. Each version is published to
[PyPI](https://pypi.org/project/tensor-spectra/) when `dev` is merged into `main`.

Result documents use `schema_version` 3.0.0 since 1.0.0, and readers accept every 3.x: new fields
are optional. Documents written by 0.x (schema 2.0.0) are upgraded on read.

## [1.0.0] - 2026-12-13

First stable release. Public names are frozen: configuration options, result fields, CLI and
figure names, and import paths that changed here will not change again before 2.0.

### Added

- `CITATION.cff` with the citation metadata of the software (author, ORCID, affiliation,
  licence, Zenodo DOI), used by GitHub's "Cite this repository" button and by the Zenodo archive.
- A Zenodo DOI, [10.5281/zenodo.25321354](https://doi.org/10.5281/zenodo.25321354), which resolves to the latest version; the README and the
  documentation home page show how to cite it.
- `flags.qk_norm_applied` on every record (`true`/`false` for projections the model normalizes,
  Qwen3 `q_norm`/`k_norm`; `null` otherwise).
- `logging.upgrade_document`: `read` and the explorer upgrade result documents written by 0.x
  (schema `2.0.0`) to schema `3.0.0`, so existing results still load.
- `viz.data.rope_comparison_table`.
- A documentation gallery (`docs/gallery.md`) of example figures from a full analysis of
  Qwen2.5-0.5B-Instruct, with the commands that draw them; `examples/gallery.sh` regenerates them.
- `approximation.low_rank.whitening.calibration_sample` on whitened targets: the benchmark sample
  (`sample_id`, `task`, `source_index`, `sequence_length`, `token_length_actual`) whose forward
  pass provided the calibration data. Weight targets, stored under `model_level`, were not
  traceable to the sample that calibrated them.
- [Limitations](docs/limitations.md) page: what TensorSpectra refuses or approximates, and what
  to do instead.
- `approximation.attention_aware.separate_kv`: also measures the attention-output error with only
  the keys, then only the values, approximated (`attention_output_error_keys_only`,
  `attention_output_error_values_only` under `low_rank` and `quantization`). The joint curve
  could not tell their effects apart.
- The `approximation` figure draws the whitened low-rank curve (dotted, labelled by what it
  measures: logits, attention output with exact keys, or projection output) when
  `approximation.low_rank.whiten` is on, and the keys-only / values-only output errors.
- `manual/`: the configurations, scripts and figures of the user manual (a PDF of worked
  examples on Qwen2.5-0.5B-Instruct, distributed separately), to reproduce each of its runs.

### Changed

- PyPI classifier `Development Status :: 5 - Production/Stable` (was `3 - Alpha`).
- Result documents use `schema_version` **3.0.0**. Readers accept every `3.x`; the major version
  changes only when fields are renamed or removed. The checkpoint format is 3: checkpoints
  written by 0.x are not resumed.
- The spectral block of the column-centered matrix is `centered_spectrum` (was `centered`, which
  also named the boolean of centered approximation blocks); `metric_depth` paths follow
  (`centered_spectrum.energy_rank.0.95`), and so does the full-report family.
- `rope_comparison` records use the paths of the spectral metrics: `norms.spectral`,
  `norms.frobenius`, `rank.stable`, `rank.effective_entropy` (were `spectral_norm`,
  `frobenius_norm`, `stable_rank`, `effective_rank`); summaries and run-level aggregates are keyed
  by these dotted paths, and pgfplots columns follow (`pre_rank_stable_mean`).
- `approximation.attention_aware.key_space` takes `pre` or `post` (was `pre_rope` or
  `post_rope`), like `targets.*.rope`.
- `qk_norm: skip` is recorded by `flags.qk_norm_applied: false`; `hook_point` no longer gets a
  `_without_qk_norm` suffix.
- `analysis.compose` takes `unit` (default), `layer` or `layer_group` (was `head`), and
  `composition.mode` reports `unit` for targets that are not composed.
- `cross_layer.granularity` takes `per_layer` (default) or `per_unit` (was `layer`).
- The `whitening` block reports `enabled` (was `applied`), and its `source` is `queries.Q`,
  `attention_probabilities` or `inputs` (was free text, e.g. `o_proj inputs`).
- Full-analysis API: `FULL_RUNS`, `FullRun`, `runs=` and `FullAnalysisOutcome.runs` (were
  `FULL_VARIANTS`, `FullVariant`, `variants=`, `.variants`), matching `--runs` and `summary.json`.
- `viz.data`: `occupied_levels_profiles`, `layer_spectra_profiles` and
  `singular_values_depth_profiles` (were `occupied_level_profiles`, `layer_spectrum_profiles`,
  `singular_value_depth_profiles`), named after their figures.
- The figure `singular_value_ratio_depth` is `condition_number_depth`.
- The TinyLlama example takes its figure options from its own arguments.
- The `approximation` figure draws the Pareto and attention-aware panels only when the run
  computed them, instead of an empty Pareto panel without `approximation.combined` and a
  placeholder without `approximation.attention_aware`.

### Removed

- The `figures` configuration section and `extraction.analysis_dtype`: they were never read.
  Configurations that still set them get an error naming the replacement (`python -m
  tensor_spectra figures` options).
- The deprecated `tensorspectra` import alias.
- `tensor_spectra.cli` re-exports `run_pipeline`, `dry_run_plan` and `RunOutcome`: import them
  from `tensor_spectra.pipeline`. `tensor_spectra.cli` exports `main` only.
- `approx.compare_rope_spectra`: use `analysis.rope_comparison`, which compares one pre-RoPE
  capture with its rotation in a single run.

### Fixed

- A layer whose attention cannot be recomputed (attention sinks, bidirectional or chunked
  attention) no longer fails the attention-aware analysis or, with whitening, the whole
  `kv_cache.V` target: attention-output errors are `null` with `attention_output_reason`, logit
  errors are still computed, and whitened `kv_cache.V` curves report `enabled: false` with the
  reason.
- An infinite `sigma_ratios` entry (`sigma_k` exactly zero) no longer makes the result fail
  schema validation: the result schema now accepts the documented `"<k>_non_finite": true` flag
  beside the `null` value.
- On Apple MPS, the pre-RoPE attention-aware analysis (`attention_aware.key_space: pre`) no
  longer fails with "Cannot convert a MPS Tensor to float64": the RoPE angles captured on the
  device leave it before the float64 cast.

## [0.9.0] - 2026-12-12

### Added

- The project is released under the MIT License (`LICENSE`, PEP 639 metadata in `pyproject.toml`).
- Documentation site built with MkDocs and the Material theme from `docs/` (`mkdocs.yml`,
  `docs/index.md` landing page, `docs` dependency group), published to GitHub Pages with mike:
  `dev` from the `dev` branch, `X.Y` aliased `latest` from `main`. A `Docs` workflow builds it in
  strict mode on pushes and pull requests.
- This changelog, linked from the README, the documentation and the PyPI project page.

### Fixed

- `tensor_spectra.__version__` read `0.2.0` when the package was imported from a source tree
  without installed metadata; it now reads `0+unknown`.

## [0.8.0] - 2026-12-12

### Added

- Full-analysis mode: `python -m tensor_spectra full --model ORG/MODEL --out DIR` runs up to four
  complementary runs (`main`, `pre_rope`, `layer`, `layer_group`), drops the targets the model does
  not support (checked on a weightless skeleton, `models.load_model_skeleton`), then renders every
  figure into `DIR/figures/<run>/<figure>/`, pgfplots tables into `DIR/tables/`, and an
  `index.html` gallery with `summary.json`. Supports `--dry-run`, `--resume`, `--skip-existing`,
  `--figures-only`, `--runs`, `--targets`, `--pgf`, and dotted overrides applied to every run.
- Figures `metric_depth` (any stored metric against layer or relative depth, several models
  overlaid, mean with min-max or 10-90% bands), `layer_spectra` (mean σᵢ of every layer or layer
  group), `occupied_levels` (occupied quantization levels and code entropy per direction of the
  combined low-rank factors), and `rope_comparison` (pre- vs post-RoPE metrics of keys and queries
  against depth).
- `figures --format dat` writes pgfplots data tables for `metric_depth`, `layer_spectra`,
  `occupied_levels` and `rope_comparison`.
- Attention model: query and KV bundles carry each layer's `AttentionSpec` (scaling, sliding
  window, logit soft-capping), and attention-aware results record an `attention_model` block.
- `analysis.offset` adds an `offset.bias` block to `weights.*` records (‖b‖, ‖b‖/σ₁, ‖b‖/‖W‖_F,
  |cos(u₁, b)|).

### Changed

- Attention-aware output errors and `kv_cache.V` whitening compute attention as each layer does
  (scaling, sliding window, soft-capping) instead of plain causal attention with `1/sqrt(d_head)`.
- A `past_key_values` capture of a sliding-window layer shorter than the prompt now fails with a
  pointer to `source: hooks`.
- The shared forward keeps only the last position's logits (`logits_to_keep=1`), about 9 GiB less
  in float32 for a 152k vocabulary at 16k tokens; captured activations are unchanged.
- Depth axes read "Layer group" under `analysis.compose: layer_group`, with ticks naming the
  source layers.

## [0.7.0] - 2026-12-10

### Added

- `cross_layer.clustering.static_metric` (default `principal_angles`): static weight targets
  cluster on a measure that does not need a shared token axis.
- Randomized `attention_probs` spectra keep exact row and column statistics and record the SVD
  parameters and derived seed.
- `combined.shared`: combined low-rank + quantization operating points chosen on the aggregate
  surface instead of copied from the first record.
- `analysis.rope_comparison`: pre- vs post-RoPE spectra compared end to end from one pre-RoPE
  capture rotated by the model's RoPE.
- The result JSON Schema describes target internals.

### Changed

- Principal angles are computed in float64, from the sines for small angles (the small cross-unit
  angles of `attention_probs` were float32 `acos` noise, ~2e-4 relative). Golden
  `analysis_default` regenerated; only principal angles move.

### Removed

- The unimplemented `longbench` benchmark and `targets.weights.matrices`; configurations that
  still set them get an explicit error.

## [0.6.0] - 2026-12-09

### Added

- Web explorer view presets and a Playwright browser test.
- `targets.kv_cache.qk_norm` and `targets.queries.qk_norm` (`apply` or `skip`): attention hooks
  apply the Q/K projection norms (Qwen3).
- `analysis.compose` (`head`, `layer`, `layer_group`) and `analysis.layer_group_size`: whole-layer
  and layer-group matrices, with a `composition` block in results.
- `analysis.offset` (offset diagnostics, centered spectra) and `analysis.sigma_ratios`; biases of
  `k_proj`/`v_proj`/`q_proj` are read into `TargetBundle.offsets`.
- `approximation.combined.{factorization, left, right, occupied_levels}` (per-factor quantization)
  and `approximation.center: column`.
- Several benchmark tasks per run, and `data.truncation` (`end`, `middle`, `start`).
- `approximation.attention_aware.key_space` (`post_rope`, `pre_rope`).
- `rank_deficient` flag on per-matrix metrics.

### Changed

- The condition number is σ₁/σ_min; rank deficiency is flagged by `rank_deficient` instead of
  reporting an infinite condition number above a fixed threshold.
- Attention hooks use the model's own `apply_rotary_pos_emb`, so Cohere and Phi queries and keys
  match the cache.
- Package author metadata is `Quentin Petit`.

## [0.5.0] - 2026-12-07

### Added

- Web explorer: overlay several runs and targets, PDF export.
- `capture_targets` gains `failures=` and `targets=`.

### Changed

- Failures are isolated per target: a failing plugin (out-of-memory error in the forward, rejected
  input, failed extraction or calibration) only fails its own targets; a failed shared forward is
  replayed once per plugin. Static targets that fail with the first sample are retried with the
  next one; a sample with a failed extraction is not checkpointed, so `--resume` captures it
  again. A failing attention-aware analysis is recorded (`stage: attention_aware`).
- Models offloaded by Accelerate are rejected at load time (and by `capture_targets`) with
  `OffloadedModelError`, which names the offloaded modules.
- Attention probabilities move to the CPU as each layer produces them and are no longer
  duplicated by cross-layer analysis (76 → 42 GB RAM on Llama-3.2-1B at T=3709).
- Run-level whitened low-rank curves are aggregated on their own ranks (they were empty).
- Result JSON is written without indentation, and `column_stats` vectors go to the NPZ sidecar as
  `dynamic_range_ref` / `excess_kurtosis_ref` when it is enabled (250 → 41 MB + 19 MB NPZ on a
  10-target Llama run). Consumers resolve them with `tensor_spectra.logging.resolve_array`.
- CLI stdout is line-buffered.

## [0.4.0] - 2026-12-04

### Added

- Whitened low rank with real calibration data: K weighted by the reading queries (logit error),
  V by their causal attention (attention-output error), weights by projection inputs captured
  with forward pre-hooks. The raw curve is always kept.
- Run-level aggregates: `aggregates.per_target`, `by_sequence_length`, `cross_target`.
  Inter-layer figures use the run-level clustering.

### Changed

- `low_rank.whitening` replaces `low_rank.whitened` and records its source.
- Attention-aware curves are reported as measured, without a monotone envelope.
- PGF figures are rendered with Matplotlib's PGF backend and compile with only
  `\usepackage{pgf}`.
- SVD signs are canonicalized, so combined approximation results match across platforms (golden
  files regenerated).
- MPS captures move to the CPU before float64 analysis.
- Checkpoint format 2: checkpoints written by 0.3.0 are not resumed.

## [0.3.0] - 2026-12-04

### Added

- Golden regression tests (`tests/test_golden.py`), deterministic synthetic bundles
  (`tensor_spectra.testing`), and stage benchmarks (`benchmarks/bench_analysis.py`).
- `run --resume`: every analyzed sample is checkpointed and an interrupted run resumes without
  recomputation.
- `tensor_spectra.results`: TypedDicts of in-memory results.
- Release workflow: CI on `dev` and `main`, release gate on pull requests into `main`, PyPI
  trusted publishing, tags and GitHub releases.

### Changed

- Cross-layer similarity, quantization, attention-aware errors and the spectral engine are
  batched and share cached decompositions (synthetic TinyLlama-shaped sample: cross-layer
  83 s → 2.5 s, approximation 35 s → 5.5 s).
- `tensor_spectra.pipeline` owns the end-to-end run; `cli/` only parses arguments (old import
  paths are re-exported). `analysis/crosslayer.py`, `viz/data.py` and `viz/figures.py` became
  packages.
- `run` no longer imports matplotlib, plotly or Dash.
- Example scripts: `examples/improved/run.sh <preset>` replaces the per-model scripts.
- MPS batches run the SVD on the CPU; example scripts pick `mps`, `cuda` or `cpu` instead of
  `device_map: auto`.

### Fixed

- Attention-aware analysis crashed with a device mismatch when captures were on the GPU.

### Deprecated

- The `tensorspectra` import alias emits a `DeprecationWarning`; import `tensor_spectra`.

## [0.2.0] - 2026-11-12

### Added

- Hugging Face model selection from the terminal and optional pinned revisions.

## [0.1.0] - 2026-11-12

First release: configuration, pinned model loading, extraction targets (KV cache, queries, hidden
states, MLP activations, attention probabilities, weights), RULER and synthetic benchmarks,
spectral engine, cross-layer similarity and clustering, low-rank and quantization approximation
errors, attention-aware errors, schema-versioned JSON results with NPZ sidecars, static figures
and a web explorer.

[1.0.0]: https://github.com/petitquentin/tensor-spectra/compare/v0.9.0...v1.0.0
[0.9.0]: https://github.com/petitquentin/tensor-spectra/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/petitquentin/tensor-spectra/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/petitquentin/tensor-spectra/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/petitquentin/tensor-spectra/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/petitquentin/tensor-spectra/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/petitquentin/tensor-spectra/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/petitquentin/tensor-spectra/compare/v0.2...v0.3.0
[0.2.0]: https://github.com/petitquentin/tensor-spectra/releases/tag/v0.2
