# AGENTS.md

Orientation for AI agents and contributors. Read this first, then
[docs/architecture.md](docs/architecture.md) for the module map and extension recipes.

## What this is

A Python library + CLI (`python -m tensor_spectra`) that extracts matrices (KV cache, queries,
hidden states, MLP activations, attention probabilities, weights) from Hugging Face causal LMs and
computes spectral/numerical descriptors, cross-layer similarity, and approximation-error curves.
Results are schema-versioned JSON (+ NPZ) consumed by figure rendering and a Dash explorer.

## Commands

```bash
uv sync --dev                       # install (Linux uses the torch CUDA 12.6 build, see pyproject)
uv run pytest                       # full suite (~20 s); excludes -m slow (network datasets)
uv run pytest tests/test_golden.py  # numerical regression gate
uv run playwright install --only-shell chromium   # once: enables tests/test_web_browser.py
uv run ruff check . && uv run ruff format --check .
uv run python benchmarks/bench_analysis.py --preset tinyllama --stages crosslayer --profile
TENSOR_SPECTRA_UPDATE_GOLDEN=1 uv run pytest tests/test_golden.py   # only for intended changes
uv run --group docs mkdocs build --strict   # documentation site (docs/ + mkdocs.yml)
```

CI (`.github/workflows/ci.yml`) runs ruff check, ruff format --check, pytest, a package build, PGF
compilation with `pdflatex`, and the explorer browser test in headless Chromium.
`.github/workflows/docs.yml` builds the documentation site in strict mode and publishes it to
GitHub Pages with `mike` (`dev` on pushes to `dev`, `X.Y` aliased `latest` on pushes to `main`).
Links from `docs/` to repository files outside the site are rewritten to GitHub URLs by
`mkdocs_hooks.py`; a new page must also be added to `nav` in `mkdocs.yml`.

Branches: work goes to `dev`; never push to `main`. `main` only takes merge-commit pull requests
from `dev`, and every push to `main` publishes a new version to PyPI (`release.yml`), so a
`dev` → `main` pull request must bump `project.version` above the latest PyPI release.
User-visible changes go under `## [Unreleased]` in `CHANGELOG.md` (Added / Changed / Removed /
Fixed); the release pull request turns that heading into the new version and date.

## Layout

```text
src/tensor_spectra/
  config/        typed schema (schema.py), YAML/overrides + revision pinning (io.py)
  models/        pinned loading, architecture introspection
  data/          benchmark adapters -> BenchmarkSample
  extraction/    registry + driver; targets/<family>.py plugins -> MatrixRecord/TargetBundle
  spectral/      pure per-matrix engine (engine.py), randomized SVD, float64 leading
                 decompositions via the Gram matrix + shared cache (decomposition.py)
  analysis/      orchestrator.py (run/analyze_target), crosslayer/ package
  approx/        low_rank, quant, combined, functional (attention-aware), orchestrator
  logging/       result document, result.schema.json, NPZ sidecars
  pipeline/      run_pipeline / dry_run_plan (end-to-end run), checkpoint.py (--resume)
  cli/           argument parsing only
  viz/           data/ (series per figure family), figures/ (builders + render), names.py
  web/           Dash explorer
  results.py     TypedDicts of in-memory results (checked against real outputs by tests)
  testing.py     deterministic synthetic bundles (tests + benchmarks)
tests/           one test module per package; golden/ data + harness
benchmarks/      stage timings and committed baselines
examples/        real-model scripts; improved/run.sh <preset>, presets in presets.sh
docs/            user docs; history/ holds the original SPECS.md and past audits
manual/          configs, scripts and figures of the PDF user manual (its LaTeX is not tracked)
```

## Conventions

- Python ≥ 3.10, ruff (line length 100, rules E,F,I,UP,B,SIM,RUF), `from __future__ import annotations`.
- Every module starts with a one-line docstring describing its responsibility; keep it accurate.
- Analysis code is target-agnostic: put architecture/target specifics in extraction plugins.
- Matrices entering analysis are 2-D, `float32`, detached, finite (`MatrixRecord` enforces it).
- Cross-layer, approximation, and attention-aware math runs in `float64`, on the CPU except the
  attention-output softmax (capture device, CPU fallback on OOM); captures may be on GPU, so move
  operands explicitly before mixing tensors.
- Never recompute a per-matrix decomposition inside a pairwise loop or across stages: cache it
  (`analysis/crosslayer/features.py`; `spectral.decomposition.DecompositionCache`, shared by
  the spectral stage, cross-layer and approximation for each target). Use `leading_svd64` when
  only the singular values and the leading vectors are needed (it goes through the smaller Gram
  matrix for large matrices); `approx.low_rank.svd64` is the exact full SVD.
- Heavy stacks (matplotlib, plotly, dash) must stay lazily imported; `run` must not import them.
- Failures are isolated per sample and per target and recorded under `failures`.
- When a result field is added, removed, or renamed, update `results.py` (tests/test_results.py
  fails otherwise) and docs/model-analysis-output.md.
- Analysis results must stay `torch.load(weights_only=True)`-safe (dicts, lists, primitives,
  tensors) so per-sample checkpoints can be restored; NumPy values are converted on save.
- Results must not change silently: if golden tests fail, either fix the regression or regenerate
  the golden files deliberately and say why in the commit message.
- Public import paths (`tensor_spectra.analysis`, `.viz`, `.viz.data`, `.viz.figures`,
  `.pipeline`, and `.cli` for `main` only) are relied on by tests, examples, and users; keep
  re-exports when moving code.

## Pitfalls

- `tests/test_golden.py::test_end_to_end_cli_matches_golden` is skipped unless
  `hf-internal-testing/tiny-random-LlamaForCausalLM` is in the local Hugging Face cache.
- Config validation is strict: e.g. `approximation.attention_aware.enabled` requires `queries.Q`
  and `kv_cache.K` in `targets.selected`; unknown keys are rejected.
- `runs/`, `figures/`, and `dist/` are local outputs (git-ignored); do not search them for code.
