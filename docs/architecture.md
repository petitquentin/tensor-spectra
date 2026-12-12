# Architecture

TensorSpectra is a linear pipeline. Each stage is a package under `src/tensor_spectra/` with a
pure, typed interface, so stages can be used and tested independently.

```text
config ──► models ──► data ──► extraction ──► analysis / spectral / approx ──► logging ──► viz / web
(YAML)     (HF load,  (bench-   (one shared      (per-matrix metrics, cross-     (JSON +      (figures from
           pinned     mark      forward, plugins  layer similarity, approximation  NPZ, schema  saved results,
           revision)  samples)  → TargetBundle)   curves)                          3.0.0)       no model)
                     └──────────────── pipeline.run_pipeline (orchestrates one run) ────────────────┘
cli: argument parsing only → pipeline / viz / web
```

## Module map

| Package | Responsibility | Entry points |
|---|---|---|
| `config` | Pydantic schema (`schema.py`), YAML + `--dotted.path value` overrides, Hub revision pinning (`io.py`) | `load_config`, `TensorSpectraConfig`, `config_hash` |
| `repro` | Seeding, environment capture, stable hashing | `set_global_seed`, `collect_environment` |
| `models` | Pinned model/tokenizer loading; architecture normalization (`n_layers`, `n_kv_heads`, …) | `load_model_and_tokenizer`, `describe` |
| `data` | Deterministic benchmark adapters (`synthetic`, `ruler`) → `BenchmarkSample` | `load_benchmark_samples` |
| `extraction` | Target plugin registry, shared forward driver, record invariants; one plugin per target family in `targets/` | `capture_targets`, `default_registry`, `MatrixRecord`, `TargetBundle` |
| `spectral` | Pure engine batched over same-shape matrices: SVD, norms, ranks, decay fit, row/column stats; randomized top-k; float64 leading decompositions (`decomposition.py`, Gram path for large matrices) shared across stages | `analyze_matrices`, `analyze_matrix`, `analyze_spectrum`, `analyze_truncated`, `randomized_svd`, `leading_svd64`, `DecompositionCache` |
| `analysis` | Target-blind orchestration over bundles (`orchestrator.py`); whole-layer / layer-group composition (`compose.py`); offset diagnostics (`offset.py`); pre/post-RoPE comparison (`rope.py`); cross-layer package (`crosslayer/`) | `run`, `analyze_target`, `attach_attention_aware`, `compose_bundle` |
| `analysis/crosslayer` | `common` → `features` (cached per-layer SVD/Gram) → `measures` → `similarity` (+ `matching`) → `clustering` → `analyze` | `analyze_cross_layer`, `similarity_matrix` |
| `approx` | Low-rank / quantization / combined curves (`orchestrator.py`), attention-aware Q/K/V errors (`functional.py`), attention recomputed as each layer attends (`attention.py`) | `analyze_bundle_approximation`, `analyze_attention_aware` |
| `logging` | Result document, JSON Schema validation, NPZ sidecars | `write_many`, `read`, `resolve_array` |
| `pipeline` | End-to-end run with per-sample and per-target failure isolation; per-sample checkpoints and `--resume` (`checkpoint.py`); full analysis of one model as several complementary runs plus a figure report (`full.py`) | `run_pipeline`, `dry_run_plan`, `CheckpointStore`, `run_full_analysis`, `plan_full_analysis` |
| `cli` | `python -m tensor_spectra {run,full,figures,explore}` parsing and dispatch | `main` |
| `viz` | Model-free result loading (`data/results.py`), series per figure family (`data/*`), Matplotlib builders per family (`figures/*`), registry/writing (`figures/render.py`); every figure of several runs in folders with an HTML index (`report.py`) | `load_results`, `render_figures`, `render_report` |
| `web` | Dash explorer reusing `viz.data` series; overlays of several (run, target) pairs, server-side result library, view presets, PDF export via the optional Kaleido | `run_server`, `build_figure` |
| `results` | `TypedDict`s of in-memory analysis results | `SpectralMetrics`, `TargetResult`, `AnalysisResult` |
| `testing` | Deterministic, model-shaped synthetic bundles for tests and benchmarks | `synthetic_bundles`, `PRESETS` |

Heavy optional stacks are imported lazily: `run` never imports Matplotlib, Plotly, or Dash.

## Data model

Every target is normalized before analysis, so analysis code never branches on model architecture.

- **`MatrixRecord`** (`extraction/records.py`): one 2-D `float32`, detached, finite matrix with
  `target`, `layer`, `unit` (head index or `None`), `axes` (`rows` ∈ `tokens|query_tokens|out_dim`,
  `cols` ∈ `channels|key_tokens|in_dim`) and `flags` (`rope_applied`, `hook_point`, optional
  `qk_norm_applied`). Invariants are enforced in `__post_init__`.
- **`TargetBundle`**: all records of one target for one sample, plus `meta`
  (`n_layers`, `n_units`, `R`, `C`, `runtime_dtype`, `kernel_forced`) and `static` (weights).
  Activation records in a bundle share one shape and axis semantics; `(layer, unit)` is unique.
  Optional `calibration` (whitening inputs) and `offsets` (per-record bias vectors, one value per
  column: `k_proj`/`v_proj`/`q_proj` biases of KV and query heads) are keyed by `(layer, unit)`;
  `rotations` (pre-RoPE keys and queries captured by hooks) maps each layer to its RoPE;
  `attention` (query and KV bundles) maps each layer to its `AttentionSpec` (scaling, sliding
  window, logit soft-capping); `output_biases` (weight bundles) holds each record's output bias,
  one value per row.
- **Results** are nested `dict`s typed by `tensor_spectra.results` (`SpectralMetrics`,
  `UnitResult`, `LayerResult`, `TargetResult`, `AnalysisResult`); `tests/test_results.py` checks
  real outputs against these types. They mirror the JSON document (`logging/result.schema.json`,
  field reference in [model-analysis-output.md](model-analysis-output.md)).

## Invariants and conventions

- Analysis is target-agnostic: anything target-specific belongs in an extraction plugin.
- Spectral metrics are computed in `float32` (from the shared float64 decomposition for large
  matrices of targets with approximation curves); approximation, cross-layer, and attention-aware
  computations use `float64` (on the CPU, except attention outputs, which run on the capture
  device with a CPU fallback). Attention logit errors use the exact Gram identity
  `||Q A^T||_F^2 = <Q^T Q, A^T A>_F` instead of forming `[T, T]` logits.
- Results must be reproducible for the same config, revision, and environment. Numerical behavior
  is frozen by golden tests (`tests/test_golden.py`); an intended change requires regenerating the
  golden files and reviewing the diff ([tests/golden/README.md](../tests/golden/README.md)).
- A failing sample or target is recorded under `failures` and never aborts the run.
- Model revisions are always pinned to a 40-character commit SHA before hashing or loading.

## Extension recipes

**Add an extraction target**
1. Add the name to `TargetName` in `config/schema.py` (plus any options model).
2. Implement a `TargetPlugin` (`extraction/registry.py`) in `extraction/targets/<name>.py`:
   `names`, `static`, optional `forward_kwargs`/`capture_context`, and `extract` (or
   `extract_static`) returning normalized `TargetBundle`s.
3. Register it in `extraction/__init__.py` (`default_registry.register(...)`).
4. Add a builder to `tensor_spectra.testing` if it should join the golden/benchmark scenarios.

**Add a spectral metric**: add its key to `results.SpectralMetrics` (and `UnitResult`), compute it batched over `[N, R, C]` in `spectral/engine.py`
(`_spectrum_metrics` for spectrum-only metrics, `_analyze_batch` otherwise; avoid per-matrix
`.item()` calls), extend `logging/result.schema.json` if the schema constrains it, document it in
[model-analysis-output.md](model-analysis-output.md), then regenerate golden files.

**Add a cross-layer measure**: implement it in `analysis/crosslayer/measures.py` using cached
`MatrixFeatures` (never recompute per-layer decompositions per pair), dispatch it in
`compare_matrices`, and add it to `CrossLayerConfig.measures` in `config/schema.py`.

**Add a figure**: series extraction in `viz/data/<family>.py`, a `*_figure` builder in
`viz/figures/<family>.py`, then register the name in `viz/names.py` and
`viz/figures/render.py::_BUILDERS`.

## Testing and performance

- `uv run pytest` runs everything except `-m slow` (network datasets).
- `tests/test_golden.py` freezes analysis outputs for synthetic scenarios and a CLI end-to-end run.
- `benchmarks/bench_analysis.py` times each analysis stage on model-shaped synthetic inputs; compare
  with `benchmarks/baselines/` ([benchmarks/README.md](../benchmarks/README.md)).
