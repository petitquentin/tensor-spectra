# TensorSpectra implementation audit

Date: 2026-07-08  
Specification audited: `SPECS.md` (Draft v4)  
Revision audited: `6f2851f` (`Step 14, web integration`)

## Executive conclusion

The implementation is substantial, internally coherent, and well tested at the unit/integration level, but it does **not yet fully implement the technical specification**. The claim in `README.md` that Steps 0–14 provide the specified pipeline is too strong.

The strongest areas are configuration and reproducibility, model loading/introspection, normalized target extraction, the spectral engine, cross-layer primitives, serialization mechanics, and the basic CLI. The main specification gaps are run-level aggregation, faithful functional-error reporting, the calibration-dependent whitening requirement, per-target extraction fault isolation, static-target clustering defaults, randomized-attention metrics/provenance, pre/post-RoPE CLI integration, and significant parts of the static/web visualization catalogue.

Overall assessment: **partially compliant; not ready to be declared specification-complete**.

## Verification performed

- `UV_CACHE_DIR=/tmp/uv-cache uv run pytest -q`: **125 passed, 1 deselected**.
- `UV_CACHE_DIR=/tmp/uv-cache uv run pytest --cov=tensorspectra --cov-report=term-missing -q`: **86% statement coverage**.
- `UV_CACHE_DIR=/tmp/uv-cache uv run ruff check .`: **passed**.
- `UV_CACHE_DIR=/tmp/uv-cache uv run ruff format --check .`: **passed**.
- The deselected test is the network-backed RULER test. It was not run, so the real benchmark integration was not independently verified in this audit.
- Source, tests, bundled JSON Schema, CLI wiring, and CI configuration were inspected requirement by requirement.

## Prioritized findings

### High — Missing run-level result aggregation

FR9–FR12 and the schema skeleton require aggregates keyed by target, cross-target agreement, and sequence length. The CLI currently computes each sample independently and writes only `analysis_summaries` plus a count-only `run_summary` (`src/tensorspectra/logging/io.py:211-219`). It does not aggregate rank trends, inter-layer matrices/clusters, or approximation curves over samples, nor does it produce `aggregates.per_target` or `aggregates.by_sequence_length`.

Impact:

- Multi-sample and length-sweep runs have no canonical aggregate scientific result.
- Consumers select the first available inter-layer/approximation block (`viz/data.py:251-265`) rather than a statistically aggregated block.
- The emitted document materially differs from the §11 result model.

Required correction: add a run-level aggregation stage grouped by target and sequence length, with explicit mean/dispersion/sample counts for scalar curves and a documented policy for matrices/clusters.

### High — Functional error curves are altered instead of reported faithfully

`analyze_attention_aware` applies `_monotonic_envelope` to measured low-rank and quantization errors (`src/tensorspectra/approx/functional.py:74-83`, `173-179`). This replaces any increase with the best earlier value. Functional attention error and quantization error are not mathematically guaranteed to be monotonic, so this can hide genuine behavior and report numbers that were never measured at the corresponding rank/bit width. The test explicitly enshrines this transformed behavior (`tests/test_functional.py:57-75`).

Impact: FR11/Step 12's purpose is measurement; post-processing the measurements into a monotone envelope makes the scientific output misleading.

Required correction: serialize raw measured curves. If a best-so-far envelope is useful, expose it as a separately named derived curve.

### High — “Whitened” low-rank mode is not the specified calibration-aware method

When no calibration tensor is supplied, `_weighting_factor` uses the matrix being approximated as its own calibration data (`src/tensorspectra/approx/low_rank.py:55-68`). The orchestration layer never supplies calibration activations (`src/tensorspectra/approx/orchestrator.py:45-51`). For weight targets, this is not activation-aware ASVD/SVD-LLM-style whitening as required by §10.7 and Step 11; it is a self-derived weighting with different semantics.

Impact: `low_rank.whiten: true` is labeled as a supported specification feature but cannot perform the specified weight-times-calibration-activation analysis.

Required correction: define and capture calibration activations, pass their covariance into weight approximation, distinguish cache weighting from weight calibration, and record calibration provenance. Until then, reject whitening for unsupported target classes or rename/document the implemented operation.

### High — Static figure PGF output is not a faithful rendering

The PNG path uses Matplotlib, but `_write_pgf` is a custom exporter that serializes only line objects and a bounding rectangle (`src/tensorspectra/viz/figures.py:266-302`). It omits images, bars, text, ticks, legends, colors, and most plot structure. Consequently, heatmaps and norm bar charts produce PGF files that pass the current marker-based test but do not contain the figure shown in PNG.

Impact: FR16/Step 13's paper-ready selectable PNG/PGF output is not met.

Required correction: use Matplotlib's PGF backend/save path (and document the LaTeX dependency), or implement a complete renderer. Tests should compare meaningful plotted content, not only `pgfpicture` text.

### High — Visualization catalogue and explorer are incomplete

The static catalogue has useful basic plots, but several required views are absent or reduced:

- No fitted decay overlay in spectra (`src/tensorspectra/viz/figures.py:53-77`).
- No condition-number depth series despite the catalogue requirement (`viz/data.py:164-194`).
- Norm views show only means, not distributions or outlier-channel bars (`viz/figures.py:138-156`).
- The “dendrogram” is only merge distance versus merge step (`viz/figures.py:179-183`).
- No cross-target cluster-agreement figure and no attention-aware approximation curves.
- Figures are emitted separately per target, so required cross-target overlays are unavailable (`viz/figures.py:327-347`).
- The web target selector is single-valued (`web/app.py:68`, `195-204`), so several targets or runs cannot be overlaid.
- Web export offers PNG/SVG but not the specified PDF (`web/app.py:140-147`).
- No view-preset import/export and no zero-install single-file HTML viewer are present.

Impact: FR16 and FR17 are only partially implemented.

### Medium — Extraction failures are isolated per sample, not per target

All activation plugins participate in one `capture_targets` call and shared context. Any plugin hook/extraction exception aborts the whole call (`src/tensorspectra/extraction/driver.py:74-99`). The CLI then records the same extraction failure against every attempted target (`src/tensorspectra/cli/runner.py:163-185`). The test for malformed input expects all selected targets to fail (`tests/test_cli.py:82-105`); it does not exercise one failing plugin alongside healthy targets.

Impact: FR14's per-target failure-and-continue behavior is not satisfied during extraction. One architecture-coupled optional target can discard otherwise valid KV/hidden-state captures.

Required correction: isolate plugin post-processing failures and preserve successful bundles. Hook/forward failures need a documented fallback policy compatible with the one-forward-pass requirement.

### Medium — Static targets do not cluster with the default configuration

The default clustering metric is CKA (`config/schema.py:164-188`), while CKA is correctly rejected for static targets (`analysis/crosslayer.py:182-186`). `analyze_cross_layer` catches that rejection and disables clustering instead of dispatching to a static-compatible measure (`analysis/crosslayer.py:603-630`). Thus a default weights-only run computes some subspace/spectral matrices but no natural layer groups.

Impact: FR10/Step 10 requires static targets to use subspace/spectral measures and produce grouping; the default behavior fails that requirement.

Required correction: make clustering metric target-class-aware (for example, CKA for activation targets and principal-angle or spectral divergence for static targets), or validate/rewrite the configuration at dry run.

### Medium — Randomized attention analysis drops non-spectral metrics and provenance

For randomized `attention_probs`, orchestration calls `analyze_spectrum` rather than `analyze_matrix` (`analysis/orchestrator.py:170-186`). `analyze_spectrum` sets row norms, column norms, column statistics, coherence, and vectors to `None` (`spectral/engine.py:304-312`), even though row/column statistics can be computed exactly without a full SVD. The randomized SVD seed, oversampling, and power-iteration values are not included in the result (`spectral/randomized.py:10-17`).

Impact: FR8's full per-matrix catalogue and NFR-R4's randomized-SVD parameter provenance are not met for this target.

Required correction: combine exact structural statistics from the source matrix with truncated-spectrum metrics, and serialize all randomized algorithm parameters and derived seed.

### Medium — Pre/post-RoPE comparison is a library helper, not an end-to-end mode

`compare_rope_spectra` exists (`approx/functional.py:210-234`), but no configuration field, runner stage, or JSON output path performs both captures and logs the comparison. The README instructs users to mutate the config and manually invoke two captures. This does not satisfy Step 12's end-to-end comparison mode.

Required correction: add a config-gated comparison workflow, one reproducible output structure, and an E2E CLI test.

### Medium — JSON Schema validation is too shallow

The bundled schema requires only a few fields on target objects and otherwise accepts arbitrary target internals (`logging/result.schema.json`, `$defs.targets`). It does not verify layers/units, axes, metric blocks, approximation/cross-layer structures, most environment value types, or the expected model metadata shape.

Impact: “schema-valid” does not ensure conformance to the §11 result contract; malformed scientific result trees can pass validation.

Required correction: define reusable schemas for target results, layers, units, metrics, references, aggregates, and metadata, while retaining explicit versioning.

### Medium — Configuration advertises an unavailable benchmark

`data.benchmark` accepts `longbench` (`config/schema.py:120-128`), but the default benchmark registry contains only `synthetic` and `ruler` (`data/__init__.py:16-18`). A validated LongBench configuration therefore fails later during adapter construction.

Impact: strict typed validation accepts an option that is not implemented.

Required correction: implement/register LongBench or remove it from the accepted literal until available.

### Low — Combined aggregate choices do not correspond to aggregate errors

Target-level combined approximation averages `best_error` across records but copies `chosen_rank` and `chosen_bits` from the first record (`approx/orchestrator.py:102-108`). Those choices need not produce the reported mean error or be optimal for the aggregate population.

Required correction: compute the aggregate surface first and choose each budget's operating point from that aggregate, or report distributions/per-record choices without presenting the first record as the aggregate choice.

### Low — `targets.weights.matrices` is unused

The typed configuration exposes a list of weight matrices (`config/schema.py:88-99`), but extraction is driven solely by names in `targets.selected`; the `matrices` field is never consulted by `WeightsPlugin` (`extraction/targets/weights.py:81-134`).

Required correction: remove the redundant field or define and implement its selection semantics.

## Step-by-step compliance summary

| Spec step | Assessment | Notes |
|---|---|---|
| 0 — Scaffolding/reproducibility | Pass | Package, deterministic seeding, environment/hash, lint, CI present. |
| 1 — Configuration | Mostly pass | Strict typed config and overrides work; unavailable `longbench` and unused weights field remain. |
| 2 — Model loading/introspection | Pass | Pinned model/tokenizer revision, dtype/device/attention settings, GQA metadata and CPU test coverage. |
| 3 — Registry/KV extraction | Pass | Normalized records, GQA expansion, flags, validation, deterministic shared capture. |
| 4 — Data adapters | Mostly pass | Synthetic and pinned RULER implemented; RULER slow test not run in this audit. |
| 5 — Spectral engine | Pass with caveat | Strong analytic tests and pure fp32 thin SVD; randomized attention path omits exact structural metrics. |
| 6 — Analysis orchestration | Mostly pass | Target-blind per-bundle analysis and granularity work; no run-level scientific aggregation. |
| 7 — JSON logging | Partial | Sidecars/non-finite handling/version checks work; schema is shallow and aggregate model differs from §11. |
| 8 — E2E CLI | Mostly pass | Run/dry-run/skip/reproducibility work; extraction failure isolation is not per target. |
| 9 — Additional targets | Mostly pass | All named plugins and shared forward exist; architecture coverage is primarily Llama-family for hook targets. |
| 10 — Cross-layer | Mostly pass | Measures/clustering primitives are substantial; default static clustering is disabled and run-level aggregation is absent. |
| 11 — Reconstruction approximation | Partial | Low-rank, quantization, and combined primitives work; calibration-aware whitening and aggregate Pareto selection do not match the spec. |
| 12 — Functional/RoPE approximation | Partial | Functional and comparison helpers exist; functional curves are altered and RoPE comparison is not E2E. |
| 13 — Static figures | Partial | PNG basics work; required catalogue elements are missing and PGF is not faithful. |
| 14 — Web explorer | Partial | Reactive single-target Dash views and PNG/SVG export work; overlays, PDF, presets, client-only build, and browser E2E are absent. |

## Test-suite assessment

The suite is fast and valuable, and 86% coverage is a good baseline. It strongly tests numerical identities, Llama extraction semantics, serialization, CLI reproducibility, and pure visualization selectors. However, passing the suite is not equivalent to satisfying the Definition of Done because several required tests are absent or weaker than specified:

- No Playwright/headless-browser E2E test for the live app/download flow.
- No stored golden JSON regression fixtures.
- No test for one failing extraction plugin while other targets succeed.
- No test of run-level aggregation across multiple samples and sequence lengths.
- PGF validity tests do not verify preservation of heatmaps, bars, labels, or legends.
- No E2E config/CLI test for pre/post-RoPE comparison.
- The functional test validates the artificial monotone envelope rather than raw measurement fidelity.
- The real RULER test is opt-in and was deselected by the default audit command.

## Recommended completion order

1. Preserve raw functional measurements and implement genuine calibration-aware whitening.
2. Add run-level per-target/per-length aggregation and align the JSON document with §11.
3. Fix per-target extraction fault isolation and static-target clustering dispatch.
4. Complete randomized-attention metrics/provenance and the RoPE comparison runner path.
5. Replace the PGF exporter and close the static/web catalogue gaps.
6. Strengthen the JSON Schema and add the missing system/golden/browser tests.

Once those items are complete, rerun the fast suite, the RULER slow test, a multi-length/multi-sample golden run, PNG/PGF content tests, and a Playwright explorer smoke test before calling the implementation specification-complete.
