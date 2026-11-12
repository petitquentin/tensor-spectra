# TensorSpectra — Requirements & Implementation Plan

**Name:** TensorSpectra (repo: `tensor-spectra`, package: `tensor_spectra`, cli: `tensor_spectra`)
**Status:** Draft v4 (design document, pre-implementation) — *v4 generalizes the unit of analysis from "KV cache matrices" to user-selected **targets** (KV cache, queries, hidden states, MLP activations, attention maps, weight matrices), keeping the KV cache as the flagship default; v3 added visualization (static PNG/PGF figures, interactive web explorer); v2 added inter-layer similarity/clustering and approximation-error measurement.*
**Scope:** A reproducible Python framework to extract **user-selected tensor populations ("targets")** from HuggingFace Transformer models across benchmarks and sequence lengths, and to compute a rich catalogue of numerical and spectral descriptors — per-matrix, **across depth** (how a target's matrices relate and cluster from layer to layer), and **under approximation** (the error of low-rank and quantized representations) — serialized to JSON, then rendered as static figures (PNG/PGF) and explored through an interactive web viewer.

---

## 1. Overview & Motivation

Low-rank and outlier structure in Transformer internals underpins a large family of efficiency methods: KV-cache compression (low-rank projection, activation-aware SVD, quantization, eviction), weight factorization, and activation quantization. Yet this structure — how rank, energy concentration, and outliers vary across **layers**, **heads**, **tasks**, **models**, and **sequence lengths** — is rarely measured systematically or reproducibly, and existing measurements are usually hard-wired to a single object of study.

`TensorSpectra` is an instrument for that measurement. It is deliberately a **read-only analysis tool**: it does not train, fine-tune, or modify models. The user selects one or more **targets** — the KV cache (the flagship and default), query states, residual-stream hidden states, MLP activations, attention maps, or static weight matrices — and the tool captures the corresponding matrices and reduces them to a versioned set of numerical descriptors. The design goal is that any reported number can be reproduced from a single config file.

The generalization rests on one observation: **everything downstream of extraction is already matrix-generic.** The spectral engine is a pure `matrix → dict` function; inter-layer similarity, approximation-error curves, JSON logging, and visualization operate on "a collection of matrices indexed by (target, layer, unit)". Only the *extraction* layer and the *semantic interpretation* of some metrics are target-specific. The architecture therefore isolates target-specificity in a small **extraction plugin registry** plus explicit **axis semantics** carried by every matrix, and keeps every other stage target-agnostic.

Beyond *per-matrix* descriptors, two further questions drive the design. First, **how do a target's matrices relate across depth** — are adjacent layers' matrices close to one another, and do layers fall into natural groups that could share a basis or a rank budget? Second, **what does approximation actually cost** — how does the error of a low-rank truncation or a quantization scheme grow with the chosen rank / bit-width, measured both as raw reconstruction error and (for the KV cache) as the functional change it induces in attention? These two axes are first-class measurements, not afterthoughts.

This document specifies the requirements and an **incremental, test-gated implementation plan**: each step has a concrete *Definition of Done* and a set of tests that must pass before the next step begins. The implementation remains **KV-first**: the generalized interfaces are built from Step 3, but the KV cache is the proving-ground target through the end-to-end milestone (Step 8); additional targets land as a dedicated step (Step 9) on top of a pipeline already known to work.

---

## 2. Goals & Non-Goals

### 2.1 Goals (G)

- **G1** — Load arbitrary causal-LM Transformers from HuggingFace by id + pinned revision.
- **G2** — Drive forward passes with inputs drawn from multiple benchmarks at configurable, controllable sequence lengths.
- **G3** — Expose maximal customization (model, **targets**, task, lengths, sample count, analysis options, output verbosity, granularity) through a single declarative config plus CLI overrides.
- **G4** — Guarantee *environment-level reproducibility*: same config + same environment → same numbers.
- **G5** — Provide one end-to-end CLI entry point that wires config → model → data → extraction → analysis → logging.
- **G6** — Let the user **select which parts of the model to analyze**: a registry of extraction plugins (**targets**) covering the KV cache (default), query states, hidden states, MLP activations, attention maps, and weight matrices — each yielding matrices in one normalized container with explicit axis semantics.
- **G7** — Extract a comprehensive catalogue of numerical/spectral descriptors of every matrix of every selected target and serialize them to schema-versioned JSON (with optional binary sidecars for bulky arrays).
- **G8** — Be extensible: new benchmarks, new metrics, new model families, and **new targets** should be addable without touching the core.
- **G9** — Measure **inter-layer (cross-depth) similarity** of a target's matrices and discover natural groupings of layers (and optionally units) via clustering.
- **G10** — Measure the **approximation error** of any target under low-rank truncation (vs rank) and quantization (vs bit-width / granularity), and their combination — plus, for the KV cache, the functional (attention/logit) error.
- **G11** — **Visualize** the results: a static, reproducible figure module (matplotlib → PNG or PGF, selectable) for paper-ready plots, and an interactive web explorer to load a JSON, vary parameters, show only what is wanted, and save the current plot.

### 2.2 Non-Goals (NG)

- **NG1** — Not a compression library. Approximation-error measurement (low-rank, quantization, and their combination) is first-class (§10.7, Steps 11–12), but it *simulates and scores* approximations to quantify their error; it is not a production/serving compressor and makes no throughput claims.
- **NG2** — Not a serving/inference-optimization system; throughput is secondary to correctness and reproducibility.
- **NG3** — Not a general interpretability toolkit: targets are **matrix populations with a fixed, registered semantics**, not arbitrary probes; there is no circuit analysis, patching, or causal intervention.
- **NG4** — No training-time quantities: no gradients, no optimizer states, no fine-tuning (the tool is inference-/checkpoint-only).
- **NG5** — No multi-GPU *analysis* parallelism in v1 (model sharding for loading is fine; the spectral engine is single-process). Batch-level parallelism is a future extension.

---

## 3. Intended Users & Use Cases

- **U1 (primary, you):** Characterize KV cache rank/energy structure across a grid of models × tasks × lengths to motivate and justify compression decisions, and to feed an empirical study.
- **U2:** A method developer who wants to *predict* the compressibility of a model's cache — or weights, or activations — before implementing a compressor (does the cheap spectral metric predict downstream loss?).
- **U3:** A researcher comparing *different parts of the same model* (e.g. does the residual stream cluster into the same depth phases as the KV cache? are weight spectra predictive of activation spectra?).
- **U4:** A reviewer / collaborator who wants to re-run a single config and obtain identical numbers.

---

## 4. Background & Key Definitions

### 4.1 Targets

A **target** is a named extraction plugin that yields a population of matrices from a model, each matrix indexed by `(layer, unit)` — where `unit` is a head index for per-head targets and absent otherwise — and carrying explicit **axis semantics** (what its rows and columns mean). Targets divide into two classes:

- **Activation targets** — produced by a forward pass, so they depend on the input sample; their row axis is the (shared) **token axis** of length $S$. Analyzed per sample, then aggregated.
- **Static targets** — read from the checkpoint (weights); input-independent, so the benchmark/sample axis does not apply. Analyzed **once per model**.

Built-in registry (v1):

| Target | Matrix per | Shape | Rows / Cols | Class | Capture |
|---|---|---|---|---|---|
| `kv_cache.K` *(default)* | (layer, head) | $S \times d$ | tokens / channels | activation | `past_key_values` |
| `kv_cache.V` *(default)* | (layer, head) | $S \times d$ | tokens / channels | activation | `past_key_values` |
| `queries.Q` | (layer, head) | $S \times d$ | tokens / channels | activation | forward hooks |
| `hidden_states` | layer (+ embeddings) | $S \times d_{\text{model}}$ | tokens / channels | activation | `output_hidden_states=True` |
| `mlp_activations` | layer | $S \times d_{\text{ff}}$ | tokens / channels | activation | forward hooks |
| `attention_probs` | (layer, head) | $S \times S$ | query tokens / key tokens | activation | eager-attention hooks |
| `weights.<proj>` | layer (opt. per head) | $d_{\text{out}} \times d_{\text{in}}$ | out-dim / in-dim | static | `state_dict` |

`weights.<proj>` covers at least `q_proj, k_proj, v_proj, o_proj` and the MLP projections (`up/gate/down`), with an option to split attention projections per head.

For the flagship target, a causal-LM forward pass over a prompt of length $S$ caches, per layer $\ell$: **Keys** $K^{(\ell)} \in \mathbb{R}^{H_{kv} \times S \times d}$ and **Values** $V^{(\ell)} \in \mathbb{R}^{H_{kv} \times S \times d}$, where $H_{kv}$ is the number of key/value heads (with GQA/MQA, $H_{kv} \le H$) and $d$ the per-head dimension. The natural objects for spectral analysis are the $S \times d$ per-head matrices. **A matrix is "tall" when $S \gg d$ (the long-context regime), so $\min(S,d)=d$ caps the number of nonzero singular values at the head dimension.**

### 4.2 Target-specific subtleties the tool must surface (not hide)

**`kv_cache` (flagship):**
- **Post-RoPE keys.** In standard HF implementations, rotary embeddings are applied to keys *inside* the attention forward, and the **post-RoPE** keys are what land in `past_key_values`. RoPE is a block-diagonal rotation: it preserves per-row norms but does **not** preserve the SVD of the full $S\times d$ matrix. Whether the "rank that matters for compression" is the pre- or post-RoPE rank is a genuine research question. **Default capture is post-RoPE via `past_key_values`; pre-RoPE capture via forward hooks is an optional, architecture-coupled mode.**
- **Values carry no RoPE.** RoPE is applied to Q and K only; cached $V$ is the projected value states.
- **GQA/MQA.** The cache stores $H_{kv}$ distinct heads. Analyzing the expanded $H$ heads would just duplicate matrices. **Default: analyze the $H_{kv}$ distinct heads; optional `expand_gqa` flag for apples-to-apples comparisons with MHA models.**
- **Attention kernel independence.** Because we capture `past_key_values` (the projected/RoPE'd K/V states), the captured tensors are **independent of the attention kernel** (SDPA vs eager vs flash-attention). The kernel changes attention *outputs*, not cache *contents*.

**`queries.Q`:** same RoPE caveat as K (post-RoPE by default when hooked after rotary application; the config records which); $H$ query heads, not $H_{kv}$.

**`hidden_states`:** captured via `output_hidden_states=True`, hence **kernel-independent** and architecture-portable; includes the embedding output as "layer 0" (optional). This is the classic setting for cross-layer CKA, which makes it the natural companion target to `kv_cache` for the inter-layer study.

**`mlp_activations`:** hook-based and architecture-coupled (the hook point — post-activation vs pre-down-projection — is a config choice and is recorded). Wide matrices ($d_{\text{ff}} \gg d_{\text{model}}$).

**`attention_probs`:** the only target that is **kernel-dependent** — fused kernels (SDPA/flash) never materialize the probability matrix, so capture forces `attn_implementation=eager`, which is recorded in the log. Cost is $O(S^2)$ memory per (layer, head) and $O(S^3)$ for a full SVD, so this target is **gated**: a configurable `max_sequence_length` guard, and **randomized/truncated SVD** (top-$k$ singular values) instead of the full decomposition. Rows are additionally structured (causal mask ⇒ lower-triangular support; rows sum to 1), which the tests exploit.

**`weights.*`:** static — no benchmark, no samples, no seed sensitivity; dtype is the checkpoint dtype (upcast to fp32 for analysis). The `data` section of the config is ignored for a weights-only run.

**Common to all activation targets:** the values reflect the model's **runtime dtype** (bf16/fp16/fp32); spectral analysis is performed after upcasting to fp32, but the values still carry the runtime-dtype rounding. The dtype is logged and is part of the reproducibility contract.

---

## 5. Functional Requirements (FR)

- **FR1** Load any `AutoModelForCausalLM`-compatible model by `(hf_id, revision, dtype, device_map, attn_implementation, trust_remote_code)`.
- **FR2** Introspect and expose architecture metadata: `n_layers, n_heads, n_kv_heads, d_head, d_ff, hidden_size, rope (bool), gqa_factor`.
- **FR3** Provide pluggable **benchmark adapters** that yield standardized samples `{input_ids, target_length, actual_length, task, source_index, metadata}`.
- **FR4** Support, at minimum, in v1: (a) a **synthetic** adapter with *exact length control* (natural-text window / repeated / random tokens), and (b) one **real long-context benchmark** with configurable task and length (RULER recommended; LongBench as an alternative).
- **FR5** Sequence length and sample count are first-class config knobs; lengths are a list (sweep), and a `force_exact_length` mode pads/truncates to hit $S$ exactly.
- **FR6** Provide a **target registry**: user selects any subset of registered targets (§4.1) in the config; each target's plugin captures its matrices in a single forward pass (activation targets share the pass) or from the checkpoint (static targets), normalizing everything into one standard container with explicit axis semantics. Unknown targets and targets unsupported by the loaded architecture fail at config-validation / dry-run time with a clear message.
- **FR7** For `kv_cache`, capture from `past_key_values` (default) or via forward hooks (optional, pre-RoPE / pre-projection).
- **FR8** Compute the full **metrics catalogue** (§10) per matrix of every selected target, with configurable granularity (`per_unit | per_layer | per_model`) and verbosity (`summary | spectra | full`).
- **FR9** Compute cross-unit (principal angles between head subspaces, where units exist) and cross-layer (rank/energy trends) aggregates, per target.
- **FR10** Compute **inter-layer similarity** within each selected target: a layer×layer similarity matrix (linear CKA by default for token-anchored targets; subspace/spectral measures for static targets), the adjacent-layer trajectory, principal-angle/Grassmann distances, spectral-profile divergence, and clustering (agglomerative + silhouette) with serialized linkage and labels.
- **FR11** Compute **approximation-error curves** for any selected target: (a) low-rank reconstruction error vs retained rank $k$ (relative Frobenius and spectral), (b) quantization error vs bit-width $b$ under configurable granularity (per-tensor / per-row / per-column / per-group) and scheme (symmetric / affine), and (c) the **combined** low-rank-then-quantize error as an error-vs-memory Pareto surface. An optional **attention-aware** mode (KV-cache targets, requires `queries.Q`) reports the error in the attention output (and logits) rather than in the raw matrix.
- **FR12** Serialize results to schema-versioned JSON (§11), keyed by target; optionally write full singular-value spectra and/or raw matrices to a `.npz` sidecar referenced from the JSON. Static targets serialize at model level (outside the per-sample tree).
- **FR13** Provide a single CLI: `python -m tensor_spectra run --config <cfg.yaml> [--dotted.override value ...]`.
- **FR14** Handle per-sample and per-target failures gracefully: record the failure, continue the run, and report a failure count in the summary.
- **FR15** Support `--dry-run` (validate config + load model + report the planned target × task × length × sample grid, including per-target architecture support, without running analysis) and `--skip-existing` (idempotent re-runs).
- **FR16** Provide a **static figure module** that consumes one or more `result.json` files (resolving `.npz` sidecars), renders the figure catalogue via matplotlib, and writes **PNG or PGF** (selectable by parameter) to an output directory, with filtering by target/model/length/layer/unit and a selectable figure subset.
- **FR17** Provide an **interactive web explorer** that loads a `result.json`, lets the user vary parameters (target, metric, layers/units, sequence length) and toggle which series are shown, updates the plots reactively, and **exports the current plot** as an image.

---

## 6. Non-Functional Requirements (NFR)

### 6.1 Reproducibility (NFR-R) — the headline requirement

- **NFR-R1** A single `set_global_seed(seed)` seeds `PYTHONHASHSEED`, `random`, `numpy`, `torch`, and `torch.cuda` (all devices).
- **NFR-R2** Determinism flags are set: `torch.use_deterministic_algorithms(True)`, `torch.backends.cudnn.deterministic=True`, `cudnn.benchmark=False`, and `CUBLAS_WORKSPACE_CONFIG=:4096:8` for deterministic CUDA GEMMs.
- **NFR-R3** Models are pinned by **commit revision**; tokenizer revision pinned; dtype explicit.
- **NFR-R4** Benchmark sample selection is driven by a seed-derived RNG; **selected `source_index` values are recorded** in the output so the exact inputs are recoverable. Randomized SVD (where used, e.g. `attention_probs`) draws from the same seeded RNG and records its parameters.
- **NFR-R5** Every run logs an **environment block**: Python, `torch`, `transformers`, `numpy`, CUDA version, GPU name, OS, and the **git SHA of `tensor_spectra` itself**.
- **NFR-R6** Each run records a **`config_hash`** (stable hash of the canonicalized config). Two runs with the same hash and the same environment block must produce identical metrics.
- **NFR-R7** *Honest caveat documented in output and README:* bitwise determinism is **not** guaranteed across different hardware or library versions. The contract is *same config + same pinned environment → same numbers*. Cross-environment drift is expected and is why the environment block is logged.

### 6.2 Performance & Resources (NFR-P)

- **NFR-P1** Memory-aware: `summary` verbosity must not retain full spectra; full spectra/matrices only when explicitly requested, and bulky arrays go to the `.npz` sidecar, not JSON.
- **NFR-P2** Singular values are computed in fp32; `compute_singular_vectors` is off by default (vectors are only needed for principal-angle / coherence / inter-layer analyses, gated by `top_k_vectors`).
- **NFR-P3** Rectangular matrices use the **thin/economy SVD** ($O(\min(R,C)^2 \max(R,C))$, never the full square basis on the long axis). Square token×token targets (`attention_probs`) use **randomized/truncated SVD** with a configured top-$k$ and a hard `max_sequence_length` guard.
- **NFR-P4** Activation targets selected together share a **single forward pass** per sample; hooks and `past_key_values` capture coexist in that pass.

### 6.3 Portability & Quality (NFR-Q)

- **NFR-Q1** CPU-only execution must work (on tiny models) so that CI runs without a GPU.
- **NFR-Q2** Typed config, `pytest` test suite, lint (ruff/black), and a JSON Schema bundled with the package.
- **NFR-Q3** Pure-function core: the spectral engine takes arrays in and returns dicts out, with no I/O or global state, so it is trivially unit-testable.
- **NFR-Q4** Target plugins declare their **architecture support** (universal / per-family / best-effort); unsupported combinations are rejected at dry-run, not at runtime.

---

## 7. System Architecture

```
                 ┌──────────────────────────────────────────────┐
   cfg.yaml ───► │ config/       (typed schema, targets, hash)   │
                 └───────────────┬──────────────────────────────┘
                                 │
        ┌────────────────────────┼─────────────────────────────┐
        ▼                        ▼                              ▼
┌───────────────┐      ┌──────────────────┐          ┌────────────────────┐
│ models/       │      │ data/            │          │ repro/             │
│ load + introspect    │ benchmark adapters│          │ seeding, env, hash │
└──────┬────────┘      └────────┬─────────┘          └────────────────────┘
       │      input_ids ◄───────┘   (skipped for static-only runs)
       ▼
┌─────────────────────────────────────────────┐
│ extraction/   TARGET REGISTRY                │   one shared forward pass:
│  targets/kv_cache.py   (past_key_values)     │   past_key_values + hooks +
│  targets/queries.py    (hooks)               │   output_hidden_states
│  targets/hidden_states.py                    │
│  targets/mlp.py        (hooks)               │   static (no forward):
│  targets/attention_probs.py (eager hooks)    │   state_dict → matrices
│  targets/weights.py    (state_dict)          │
└──────────┬──────────────────────────────────┘
           ▼   TargetBundle(s): matrices + axis semantics
┌────────────────────────┐     pure functions: matrix → metrics dict
│ spectral/  (core engine)│  ── singular values, ranks, norms, decay, …
└──────────┬─────────────┘
           ▼
┌────────────────────────┐  apply engine over (target, layer, unit);
│ analysis/ (orchestration)│  aggregate; cross-layer; approx curves
└──────────┬─────────────┘
           ▼
┌────────────────────────┐
│ logging/ (JSON + npz)   │  schema-versioned, keyed by target
└──────────┬─────────────┘
           ▼
     runs/<run_name>/result.json  (+ result.npz)
           │
           ├──► viz/  (static figures: matplotlib → PNG/PGF)
           └──► web/  (interactive explorer: Dash / Plotly.js)

   cli/  (run | dry-run | figures | explore) ties everything together
```

**Module list:** `config`, `repro`, `models`, `data`, `extraction` (with `extraction/targets/` registry), `spectral`, `analysis`, `approx`, `logging`, `viz`, `web`, `cli`. The `viz` and `web` modules are pure **consumers** of the JSON logs (+ `.npz` sidecars) and never touch models; they share a single `viz/data.py` layer that turns a `result.json` into plottable series. Everything downstream of `extraction/` is **target-agnostic**: it sees only `TargetBundle`s.

---

## 8. Configuration Schema (illustrative)

A YAML can drive a run; any field is overridable on the CLI via dotted paths. Alternatively,
`run --model <hf-id>` uses schema defaults without a YAML file. `--revision` accepts a commit
SHA, branch, or tag; if omitted with `--model`, the latest `main` is resolved to an immutable
commit SHA before hashing, loading either artifact, or recording results. A revision already
pinned in a YAML is preserved unless the model or revision is explicitly overridden.

```yaml
seed: 1234
run_name: llama32-1b_ruler_niah

output:
  dir: ./runs
  verbosity: summary          # summary | spectra | full
  save_sidecar_npz: true      # full spectra / matrices go here, not JSON
  float_precision: 6

model:
  hf_id: meta-llama/Llama-3.2-1B
  revision: <commit-sha>       # optional input; omitted/branch/tag resolves to a pinned SHA
  dtype: bfloat16              # bfloat16 | float16 | float32
  device_map: auto
  attn_implementation: sdpa    # forced to eager iff attention_probs selected
  trust_remote_code: false

targets:                       # WHAT to analyze — §4.1 registry
  selected: [kv_cache.K, kv_cache.V]   # default; any subset of the registry
  kv_cache:
    source: past_key_values    # past_key_values | hooks
    rope: post                 # post (default) | pre (hooks only)
    expand_gqa: false
  queries:
    rope: post
  hidden_states:
    include_embeddings: true   # hidden_states[0] as "layer 0"
  mlp_activations:
    point: post_activation     # pre_activation | post_activation | down_proj_in
  attention_probs:
    max_sequence_length: 4096  # hard guard (S×S memory / SVD cost)
    svd: randomized            # randomized | full (short S only)
    top_k: 64
  weights:
    matrices: [q_proj, k_proj, v_proj, o_proj, up_proj, down_proj]
    per_head_split: true       # split attention projections per head

data:                          # ignored for static-only (weights) runs
  benchmark: ruler             # ruler | longbench | synthetic
  task: niah_single_1
  sequence_lengths: [1024, 4096, 16384]   # sweep
  n_samples: 50
  force_exact_length: false
  synthetic_mode: natural      # natural | repeated | random (synthetic only)

extraction:
  analysis_dtype: float32

analysis:
  granularity: per_unit        # per_unit | per_layer | per_model
  compute_singular_vectors: false
  top_k_vectors: 16
  numerical_rank_tol_rel: [1.0e-1, 1.0e-2, 1.0e-3]
  energy_thresholds: [0.90, 0.95, 0.99]
  decay_fit: { type: power_law, index_range: [1, null] }   # or exponential
  per_row_norms: true          # rows = tokens for activation targets
  per_col_norms: true          # cols = channels for activation targets
  cross_unit_principal_angles: true
  cross_layer_summary: true

cross_layer:                   # inter-layer (cross-depth) structure — §10.6
  enabled: true
  targets: null                # null = all selected targets
  measures: [cka, principal_angles, spectral_divergence]  # + procrustes, raw (opt)
  granularity: layer           # layer (unit-concatenated) | per_unit
  top_k_subspace: 16           # for principal-angle / Grassmann
  per_unit_matching: hungarian # hungarian | identity  (per_unit only)
  clustering:
    method: agglomerative      # agglomerative | spectral | none
    metric: cka                # similarity feeding the distance (1 - sim)
    linkage: average
    select_k: silhouette       # silhouette | fixed | none
    fixed_k: null

approximation:                 # fidelity under approximation — §10.7
  enabled: true
  targets: null                # null = all selected targets
  low_rank:
    ranks: [1, 2, 4, 8, 16, 32, 64]   # absolute k (or fractions of min dim)
    error_norms: [frobenius, spectral]
    whiten: false              # activation-aware (ASVD-style) variant
    per_row_error: false
  quantization:
    bits: [2, 3, 4, 8]
    scheme: affine             # affine | symmetric
    granularity: per_col       # per_tensor | per_row | per_col | per_group
    group_size: 128            # used when granularity == per_group
    clip_percentile: null      # optional outlier clipping before quantizing
  combined:
    enabled: true
    budgets_bits_per_value: [1.0, 2.0, 4.0]   # memory budget → (k,b) Pareto
  attention_aware:
    enabled: false             # KV targets only; requires queries.Q

figures:                       # static rendering (Step 13)
  format: png                  # png | pgf
  out_dir: ./figs
  dpi: 200                     # raster (png) resolution
  style: tensor_spectra-default  # shared rcParams / palette
  fig_size: [6.0, 4.0]         # inches
  only: null                   # null = all; else a list of figure names
  filters:
    targets: null              # null = all present in the JSON
    models: null
    sequence_lengths: null
    layers: null
    units: null
```

---

## 9. Data Model

A normalized in-memory container, independent of HF internals and shared by all targets:

```python
MatrixRecord:                 # one matrix of one target
    target: str               # e.g. "kv_cache.K", "hidden_states", "weights.q_proj"
    layer: int
    unit: int | None          # head index for per-head targets, else None
    matrix: float32[R, C]
    axes: { rows: "tokens" | "query_tokens" | "out_dim",
            cols: "channels" | "key_tokens" | "in_dim" }
    flags: { rope_applied: bool | None, hook_point: str | None }

TargetBundle:                 # all matrices of one target for one capture
    target: str
    static: bool              # True for weights (no sample axis)
    records: list[MatrixRecord]
    meta: { n_layers, n_units, R, C, runtime_dtype, kernel_forced: bool }
```

Invariants (asserted at construction): all matrices finite; for activation targets, `R == actual_length` on the token axis and all records of one bundle share shape; per-layer `kv_cache.K`/`V` bundles agree on `(H_kv, S, d)`; analysis matrices are fp32; `axes` is always populated. For `kv_cache`: `K.flags.rope_applied is True`, `V.flags.rope_applied is False` under default capture (documented invariant).

---

## 10. Spectral & Numerical Metrics Catalogue

All metrics operate on a single matrix $A \in \mathbb{R}^{R\times C}$ with singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r > 0$, $r = \mathrm{rank}(A) \le \min(R,C)$. Computed per `(target, layer, unit)` for every selected target. **The metrics are target-agnostic; their *interpretation* attaches to the axis semantics** — e.g. "per-row norms" become *per-token* statistics (attention sinks) when `rows: tokens`, and *per-output-neuron* statistics when `rows: out_dim`. The flagship notation below uses $S \times d$ (activation targets); everything applies verbatim to $d_{\text{out}} \times d_{\text{in}}$ weight matrices.

### 10.1 Norms
| Metric | Definition |
|---|---|
| Frobenius | $\lVert A\rVert_F = \sqrt{\sum_i \sigma_i^2}$ |
| Spectral | $\lVert A\rVert_2 = \sigma_1$ |
| Nuclear | $\lVert A\rVert_* = \sum_i \sigma_i$ |

### 10.2 Rank descriptors
| Metric | Definition | Notes |
|---|---|---|
| Stable rank | $r_{\text{stab}} = \lVert A\rVert_F^2 / \lVert A\rVert_2^2 = \big(\sum_i \sigma_i^2\big)/\sigma_1^2$ | Continuous, robust to tiny $\sigma$; $\le \mathrm{rank}$ |
| Effective rank (entropy) | $\mathrm{erank} = \exp(H)$, $H = -\sum_i p_i \ln p_i$, $p_i = \sigma_i/\sum_j \sigma_j$ | Roy–Vetterli (verify ref). $\ell_1$-normalized $\sigma$. A $\sigma^2$ variant is also recorded. |
| Numerical rank @ $\tau$ | $\#\{i : \sigma_i > \tau\,\sigma_1\}$ (relative) | Computed at each $\tau$ in `numerical_rank_tol_rel` |
| Energy rank @ $\eta$ | $k_\eta = \min\{k : E(k) \ge \eta\}$, $E(k)=\big(\sum_{i\le k}\sigma_i^2\big)/\sum_i \sigma_i^2$ | **The direct low-rank compression target**: components needed to keep fraction $\eta$ of Frobenius energy |
| Condition number | $\kappa = \sigma_1/\sigma_{\min}$ | $\sigma_{\min}$ over $\min(R,C)$ (report inf if rank-deficient) |

*Truncated-spectrum caveat:* when only the top-$k$ singular values are available (randomized SVD on `attention_probs`), metrics that need the full spectrum (nuclear norm, condition number, entropy rank over all $\sigma$) are reported as **bounds/partial** with an explicit `spectrum: truncated@k` flag, never silently as exact values.

### 10.3 Spectral decay
- **Power-law fit:** least-squares of $\log \sigma_i = \log c - \alpha \log i$ over `index_range`; report $\alpha$ and $R^2$.
- **Exponential fit (alt.):** $\log \sigma_i = \log c - \beta i$; report $\beta$ and $R^2$.
- Steeper decay (larger $\alpha$/$\beta$, high $R^2$) ⇒ more compressible.

### 10.4 Structural / quantization-relevant statistics
| Metric | Definition | Interpretation by axis semantics |
|---|---|---|
| Per-row norms | $\{\lVert A_{i,:}\rVert_2\}_{i=1}^R$ → max/mean/p50/p99 | rows = tokens ⇒ **attention-sink / heavy-token detection**; rows = out-dim ⇒ dominant output neurons |
| Per-column norms | $\{\lVert A_{:,j}\rVert_2\}_{j=1}^C$ → max/mean/p50/p99 + outlier count | cols = channels ⇒ **massive-activation / outlier-channel detection → quantization difficulty**; cols = in-dim ⇒ input-feature importance |
| Dynamic range / kurtosis (per column) | range and excess kurtosis of column entries | Affine-quantization headroom |
| Coherence (optional, needs vectors) | $\mu = \frac{R}{k}\max_i \lVert P_{U_k} e_i\rVert^2$ from top-$k$ left vectors | Spikiness of dominant subspace |

### 10.5 Cross-unit / cross-layer scalar trends (optional, need vectors)
- **Principal angles** between top-$k$ left subspaces of unit $a$ and unit $b$ within a layer (per-head targets): $\theta = \arccos(\text{svals}(U_a^\top U_b))$ → mean angle per layer. Small angles ⇒ head redundancy ⇒ shared/grouped low-rank potential.
- **Cross-layer trends:** vectors of `erank`, `k_{0.95}`, etc. indexed by layer (early vs late layer behavior), per target.

*(This subsection covers cross-**unit** subspace angles and cross-layer trends of **scalar** metrics. Matrix-to-matrix similarity **between layers** — CKA, subspace angles, clustering into groups — is covered in §10.6.)*

> **Implementation note:** every quantity above is a deterministic function of $\{\sigma_i\}$ (and, where flagged, the top-$k$ singular vectors). This is what makes the core engine exhaustively unit-testable on matrices with *known* spectra, independent of any target.

### 10.6 Inter-layer (cross-depth) similarity & grouping

Where §10.5 tracks *scalar* metrics across depth, this section compares the **matrices themselves** between layers, within a single target (K-to-K, V-to-V, hidden-to-hidden, `q_proj`-to-`q_proj`, …). Because each layer has its own learned projection, the coordinate frames of layer $i$ and layer $j$ are **not** directly comparable, so entry-wise distances are unreliable across depth; the measures below are **basis-robust**. Which measures apply depends on the target class:

- **Activation targets** share the **token axis** (the same $S$ input tokens flow through every layer), which anchors sample-based similarity: at `granularity: layer` a layer is represented by its unit-concatenated matrix $\bar{A}^{(\ell)}\in\mathbb{R}^{S\times (n_{\text{units}} \cdot C)}$ (rows = tokens); at `per_unit`, layers are compared unit-by-unit (with optional Hungarian matching, since unit identity is not canonical across layers). All measures in the table apply.
- **Static targets (weights)** have **no shared sample axis**, so token-anchored CKA is undefined and is **disabled**; comparison uses the measures that need only the matrices' own geometry — principal angles between right (input-side, shared $d_{\text{model}}$) or left (output-side) singular subspaces, spectral-profile divergence, and Procrustes when shapes match.

| Measure | Definition | Applies to | Invariances / notes |
|---|---|---|---|
| **Linear CKA** (default, activation) | $\mathrm{CKA}(X,Y)=\dfrac{\lVert Y^\top X\rVert_F^2}{\lVert X^\top X\rVert_F\,\lVert Y^\top Y\rVert_F}$ on column-centered $X,Y\in\mathbb{R}^{S\times m}$ | activation | $\in[0,1]$; invariant to orthogonal transforms and isotropic scaling; operates on the $S\times S$ token-Gram (shared axis) |
| **Principal angles / Grassmann** | $\theta_l=\arccos\!\big(\mathrm{svals}(U_k^{(i)\top}U_k^{(j)})\big)$ on top-$k$ subspaces; chordal distance $d_{\mathrm{ch}}=\sqrt{\sum_l\sin^2\theta_l}$ | both (token subspaces for activations; input/output-side subspaces for weights) | Rotation-invariant within the subspace |
| **Spectral-profile divergence** | cosine + Jensen–Shannon (or Hellinger) between normalized spectra $p_i=\sigma_i/\sum_j\sigma_j$ | both | Cheap, singular-value-only; captures spectrum *shape* only, not alignment |
| **Procrustes-aligned distance** (opt) | $\min_{R\in O(m)}\lVert \bar A^{(i)}R-\bar A^{(j)}\rVert_F/\lVert\bar A^{(i)}\rVert_F$ (orthogonal Procrustes) | both (shape-matched) | Removes rotational ambiguity; residual is a meaningful aligned distance |
| **Raw Frobenius** (reference only) | $\lVert \bar A^{(i)}-\bar A^{(j)}\rVert_F/\lVert\bar A^{(i)}\rVert_F$ | both (shape-matched) | **Basis-dependent across layers** — reported for reference, not as the primary signal |

**Outputs (per target).**
- An $L\times L$ similarity matrix $M$ (symmetric, unit diagonal) per selected measure.
- **Adjacent-layer trajectory** $M_{\ell,\ell+1}$ vs depth $\ell$ — the direct answer to "*are layers $i$ and $i{+}1$ close?*"; dips mark phase boundaries.
- **Natural groups via clustering:** agglomerative clustering on the distance $1-M$ (or the chordal/Procrustes metric), reporting the linkage (dendrogram), cluster labels, and silhouette; the cluster count is chosen by silhouette or fixed. Block structure along the diagonal of $M$ indicates contiguous depth phases. Spectral clustering is an alternative.
- **Cross-target comparison (derived, free):** because each target yields its own $M$ and cluster labels, the tool can report whether *different targets agree on the depth phases* (e.g. do `hidden_states` and `kv_cache.K` cluster the same layers together? label agreement via adjusted Rand index). This is a pure post-processing step over per-target outputs.

**Why it matters.** Tight clusters or high adjacent-layer similarity mean a group of layers could **share a low-rank basis or rank budget** (cross-layer KV sharing, cf. *xKV*; cross-layer weight sharing for static targets) — the actionable payoff, and a hypothesis this section is built to test.

### 10.7 Approximation-error descriptors

How much information a compressed representation discards, as a function of the compression knob. Computed per matrix `(target, layer, unit)` and aggregated; the curve over the knob is the primary output, per target. Low-rank and quantization apply to **any** target (compressing weights is as meaningful as compressing the cache); the functional (attention-aware) mode is KV-specific.

**Low-rank truncation (vs rank $k$).** For $A=U\Sigma V^\top$, the rank-$k$ truncation $A_k=U_k\Sigma_k V_k^\top$ is optimal (Eckart–Young–Mirsky), so the error is *analytic in the singular values*:
- Relative Frobenius: $\epsilon_F(k)=\dfrac{\lVert A-A_k\rVert_F}{\lVert A\rVert_F}=\sqrt{\dfrac{\sum_{i>k}\sigma_i^2}{\sum_i\sigma_i^2}}=\sqrt{1-E(k)}$ — exactly the complement of the energy-rank metric (§10.2).
- Relative spectral: $\epsilon_2(k)=\sigma_{k+1}/\sigma_1$.
- Optional per-row reconstruction error to localize degradation (per-token for activation targets).
- An activation-aware **whitened** variant minimizes the error in an input-weighted norm (ASVD/SVD-LLM style) rather than raw Frobenius — defined for weight targets (weight × calibration-activation whitening) and for cache matrices.

**Quantization (vs bit-width $b$).** Simulate $b$-bit quantize→dequantize $\hat A$:
- Uniform **affine** (asymmetric): per group, $s=\dfrac{\max-\min}{2^b-1}$, $\hat A=s\cdot\mathrm{round}\!\big(\tfrac{A-\min}{s}\big)+\min$; **symmetric** uses max-abs with zero offset.
- **Granularity** (axis sharing the scale): per-tensor, per-row, per-column, or per-group ($g$). For `kv_cache`, per-row = per-token and per-column = per-channel.
- Metrics: relative Frobenius $\lVert A-\hat A\rVert_F/\lVert A\rVert_F$ and SQNR $=10\log_{10}\!\big(\lVert A\rVert_F^2/\lVert A-\hat A\rVert_F^2\big)$ dB.
- **Expected K-vs-V asymmetry (flagship):** K carries **per-channel** outliers while V is smoother, so per-channel quant typically suits K and per-token suits V (cf. *KIVI*); sweeping `granularity` measures this directly (ties to the outlier stats in §10.4). Optional percentile clipping handles extreme outliers. The same sweep applied to `weights.*` reproduces the classic weight-quantization granularity story.

**Combined low-rank + quantization (error vs memory).** Truncate to rank $k$, then quantize the stored factors (e.g. $U_k\Sigma_k$ and $V_k$) to $b$ bits. Memory $\approx (R+C)\,k\,b$ bits (+ scales/zero-points) vs $R\,C\,b_0$ for the dense matrix. Output: the error-vs-memory **Pareto surface** over $(k,b)$ — the artifact that justifies a compressor's operating point (and the bridge to your low-rank + affine-quant pipeline).

**Attention-aware (functional) error (KV targets only, optional).** Raw reconstruction error is a proxy; what matters is the attention output. Requires `queries.Q` to be selected; with $\tau=1/\sqrt{d}$:
- Logit error: $\lVert QK^\top - Q\hat K^\top\rVert_F/\lVert QK^\top\rVert_F$.
- Attention-output error: $\dfrac{\lVert \mathrm{Attn}(Q,K,V)-\mathrm{Attn}(Q,\hat K,\hat V)\rVert_F}{\lVert \mathrm{Attn}(Q,K,V)\rVert_F}$, with $\mathrm{Attn}=\mathrm{softmax}(\tau\,QK^\top+\text{causal mask})\,V$.
- This is the honest link between "small error on the matrix" and "small error on what the model computes." (An analogous *layer-output* functional error for weight targets is a future extension, not v1.)

> **Implementation note (§10.6–10.7).** The low-rank error curve is fixed by the singular values, so it cross-checks against §10.2 to machine precision; quantization and functional errors are simulated but validated against closed-form values (uniform-quant MSE $\approx s^2/12$; zero error at full rank / full precision). These analytic anchors keep the modules unit-testable without a model — and without any specific target.

---

## 11. JSON Log Schema (skeleton)

`schema_version` is mandatory and checked on read (**2.0.0**: results keyed by target; static targets at model level). NaN/Inf are forbidden in JSON (serialized as `null` with a co-located boolean flag). Bulky arrays (`singular_values`, raw matrices) live in the `.npz` sidecar referenced by key.

```json
{
  "schema_version": "2.0.0",
  "run": {
    "run_name": "...", "config_hash": "...", "config": { },
    "targets_selected": ["kv_cache.K", "kv_cache.V"],
    "environment": { "python": "", "torch": "", "transformers": "",
                     "numpy": "", "cuda": "", "gpu": "", "os": "", "git_sha": "" },
    "timestamps": { "start": "", "end": "" },
    "model_metadata": { "n_layers": 16, "n_heads": 32, "n_kv_heads": 8,
                        "d_head": 64, "d_ff": 8192, "hidden_size": 2048,
                        "rope": true, "gqa_factor": 4 }
  },
  "model_level": {
    "targets": {
      "weights.q_proj": {
        "layers": [ { "layer": 0, "units": [ { "unit": 0, "axes": {"rows": "out_dim", "cols": "in_dim"},
                                               "norms": {}, "rank": {}, "energy_rank": {},
                                               "decay": {}, "row_norm_stats": {}, "col_norm_stats": {},
                                               "singular_values_ref": "npz://weights.q_proj/L0/U0" } ] } ]
      }
    }
  },
  "samples": [
    {
      "sample_id": 0, "task": "niah_single_1",
      "sequence_length": 4096, "token_length_actual": 4096, "source_index": 173,
      "targets": {
        "kv_cache.K": {
          "layers": [
            {
              "layer": 0,
              "units": [
                {
                  "unit": 0,
                  "axes": { "rows": "tokens", "cols": "channels" },
                  "norms": { "frobenius": 0, "spectral": 0, "nuclear": 0 },
                  "rank": { "stable": 0, "effective_entropy": 0,
                            "numerical": { "1e-1": 0, "1e-2": 0, "1e-3": 0 } },
                  "energy_rank": { "0.90": 0, "0.95": 0, "0.99": 0 },
                  "condition_number": 0,
                  "decay": { "alpha": 0, "r2": 0 },
                  "row_norm_stats": { "max": 0, "mean": 0, "p50": 0, "p99": 0 },
                  "col_norm_stats": { "max": 0, "mean": 0, "p50": 0, "p99": 0, "outlier_count": 0 },
                  "spectrum": "full",
                  "singular_values_ref": "npz://kv_cache.K/L0/U0"
                }
              ],
              "layer_summary": { "effective_entropy_mean": 0, "energy_rank_0.95_mean": 0,
                                 "cross_unit_principal_angle_mean": 0 }
            }
          ]
        },
        "kv_cache.V": { }
      }
    }
  ],
  "aggregates": {
    "per_target": {
      "kv_cache.K": {
        "cross_layer_trends": { "effective_entropy_by_layer": [], "energy_rank_0.95_by_layer": [] },
        "inter_layer_similarity": {
          "measure": "cka", "granularity": "layer",
          "matrix": [[]], "adjacent_curve": [],
          "clustering": { "labels": [], "linkage": [], "silhouette": 0.0 }
        },
        "approximation": {
          "low_rank": { "ranks": [], "frobenius_error": [], "spectral_error": [] },
          "quantization": { "bits": [], "frobenius_error": [], "sqnr_db": [], "granularity": "per_col" },
          "combined": { "budgets_bits_per_value": [], "best_error": [], "chosen_rank": [], "chosen_bits": [] },
          "attention_aware": { "enabled": false, "logit_error_by_rank": [], "attn_output_error_by_rank": [] }
        }
      }
    },
    "cross_target": {
      "cluster_label_agreement": { "kv_cache.K|hidden_states": { "adjusted_rand_index": 0.0 } }
    },
    "by_sequence_length": { "4096": { } }
  },
  "failures": [ { "sample_id": 0, "target": "mlp_activations", "stage": "extraction", "error": "" } ]
}
```

---

## 12. Implementation Plan (Incremental, Test-Gated)

Each step is self-contained, builds on the previous, and may not be considered complete until **all** of its tests pass. Tiny models (e.g. `hf-internal-testing/tiny-random-LlamaForCausalLM` or a small GQA test model) keep the suite CPU-only and fast. **The plan is KV-first:** the target *interfaces* exist from Step 3, but only the `kv_cache` plugin is implemented until the pipeline is proven end to end (Step 8); the remaining targets land in Step 9.

### Step 0 — Scaffolding & reproducibility core
**Build:** package layout, `pyproject`, lint config, CI skeleton; `repro.set_global_seed`, `repro.collect_environment`, `repro.config_hash`.
**Definition of Done / tests:**
- `pytest` runs; `import tensor_spectra` succeeds.
- Two calls to `set_global_seed(7)` each followed by `torch.randn(1000)` and `np.random.rand(1000)` yield **identical** arrays.
- `collect_environment()` returns a non-empty dict containing torch/transformers/numpy/python/git_sha keys.
- Determinism flags set without error on a CPU-only box.

### Step 1 — Configuration system
**Build:** typed schema for §8 (including the `targets` block); YAML load, dotted CLI overrides, validation, `config_hash`.
**Definition of Done / tests:**
- **Round-trip:** load → dump → reload is semantically equal.
- **Override:** `--model.dtype float32` and `--targets.selected "[kv_cache.K]"` change the loaded values.
- **Validation:** `dtype: float7`, `n_samples: -1`, empty `sequence_lengths`, and an **unknown target name** each raise a clear error.
- **Hash stability:** `config_hash` is identical across two loads of the same file and **changes** when any field is mutated.

### Step 2 — Model & tokenizer loading + introspection
**Build:** `models.load_model_and_tokenizer(cfg)`; `models.describe(model)` → architecture metadata.
**Definition of Done / tests:**
- Load tiny model at pinned revision; `describe()` returns `n_layers, n_heads, n_kv_heads, d_head, d_ff, hidden_size, rope, gqa_factor` matching the model's `config`.
- For a GQA tiny model, `n_kv_heads < n_heads` and `gqa_factor == n_heads / n_kv_heads`.
- **Determinism:** two loads + forward on the same `input_ids` (CPU, fp32, same seed) → identical logits (`allclose`, atol 0).
- Tokenizer encodes a fixed string to a fixed-length id sequence.

### Step 3 — Extraction framework, target registry & the `kv_cache` target
**Build:** the `TargetBundle`/`MatrixRecord` container (§9) with axis semantics; the target **registry** (register/resolve/validate, per-target architecture-support declaration); a shared-forward-pass capture driver; and the first plugin, `kv_cache` (via `past_key_values`).
**Definition of Done / tests:**
- **Registry:** `resolve("kv_cache.K")` returns the plugin; an unknown name raises at validation time; a plugin can declare an unsupported architecture and be rejected at dry-run.
- For a length-$S$ prompt, the `kv_cache` bundles have `n_layers × n_kv_heads` records; each matrix has shape `[S, d_head]`; `axes == {rows: tokens, cols: channels}`.
- `meta.R == input_ids.shape[-1]`; all matrices finite; analysis dtype is fp32.
- **Determinism:** identical matrices across two runs (`allclose`, atol 0, CPU fp32).
- GQA model: bundle holds `n_kv_heads` units; with `expand_gqa: true` it holds `n_heads` (extra units exact duplicates of their group).
- `K.flags.rope_applied is True`, `V.flags.rope_applied is False` (documented invariant).

### Step 4 — Data / benchmark adapters
**Build:** adapter interface; **synthetic** adapter (exact-length: natural-text window / repeated / random) and **one real benchmark** (RULER subset recommended; gate heavy downloads behind `@pytest.mark.slow`). Static-only runs (weights) bypass this stage.
**Definition of Done / tests:**
- Synthetic, `force_exact_length: true`, target $T$: every sample tokenizes to **exactly** $T$.
- Synthetic, natural mode: lengths within a stated tolerance of $T$.
- `n_samples` honored exactly.
- **Deterministic selection:** same seed → same `source_index` list; indices recorded in the sample objects.
- Real-benchmark adapter (slow test): loads the named task, honors a length setting, and is reproducible across two runs.

### Step 5 — Core spectral engine *(the rigorous gate)*
**Build:** pure functions `matrix → dict` implementing the entire §10.1–10.5 catalogue using the **thin SVD**; a truncated-spectrum mode (top-$k$ input) with the partial/bounds flags of §10.2.
**Definition of Done / tests (pin exact values):**
- Construct $A = U\,\mathrm{diag}(s)\,V^\top$ with $s=[4,3,2,1,0,0]$ and random orthonormal $U,V$:
  - recovered $\sigma$ match $s$ to `1e-6`;
  - `nuclear == 10`, `frobenius == sqrt(30)`, `spectral == 4`;
  - `stable_rank == 30/16`;
  - `numerical_rank(τ_rel=0.2) == 4`;
  - `energy_rank(1.0) == 4`.
- **Identity** $I_n$: all $\sigma=1$, `condition_number == 1`, `stable_rank == n`, `effective_entropy ≈ n`, `energy_rank(1.0) == n`.
- **Rank-1** matrix: `stable_rank ≈ 1`, `effective_entropy ≈ 1`, `energy_rank(0.99) == 1`.
- **Power-law** $\sigma_i = i^{-\alpha}$ (known $\alpha$): fitted exponent recovers $\alpha$ within tolerance, $R^2 \approx 1$.
- **Cross-check** $\sigma$ vs `numpy.linalg.svd` and norms vs `numpy.linalg.norm` on random matrices (`allclose`).
- **Shapes:** tall ($R\gg C$) and wide ($R\ll C$) both return $\min(R,C)$ singular values.
- **Truncated mode:** given only the top-$k$ of a known spectrum, full-spectrum metrics carry the `truncated@k` flag and partial values match the analytic partial sums.
- **Edge cases:** all-zero matrix and NaN/Inf input handled per documented policy (flag, not crash).

### Step 6 — Analysis orchestration over targets
**Build:** `analysis.run(bundles, cfg)` applying the engine across all `(target, layer, unit)`; per-layer aggregation; cross-unit principal angles (per-unit targets); cross-layer scalar trends; granularity & verbosity handling. The orchestrator consumes `TargetBundle`s and is **target-blind** beyond axis semantics.
**Definition of Done / tests:**
- On the tiny model with `kv_cache.K/V` selected: result tree has `n_layers × n_kv_heads` entries per target; each entry carries the full metric set and its `axes`.
- **Target-agnostic check:** a hand-built synthetic bundle with `rows: out_dim` semantics flows through unchanged (proves no KV assumption leaked into orchestration).
- **Aggregation correctness:** per-layer mean/p99 of a chosen metric matches an independent numpy computation over the same units.
- **Principal angles:** two identical synthetic units → angles `≈ 0`; two orthogonal-subspace units → angles `≈ π/2`.
- **Verbosity:** `summary` mode stores no `singular_values`; `spectra` mode stores them; `per_model` granularity collapses unit detail.
- **Memory:** full pass on the tiny model stays under a configured budget.

### Step 7 — JSON logging & serialization
**Build:** `logging.write(result, cfg)` → schema-versioned (2.0.0) JSON keyed by target + optional `.npz`; model-level tree for static targets; NaN/Inf policy; numpy→list; bundled JSON Schema.
**Definition of Done / tests:**
- Output **validates** against the bundled JSON Schema (`jsonschema` passes), including a fixture containing both a per-sample target and a `model_level` static target.
- No NaN/Inf in JSON; reload preserves types (int/float/list).
- **Reproducibility:** two runs with the same seed produce **identical JSON** after masking whitelisted volatile fields (`timestamps`, durations, hostname).
- `.npz` sidecar reloads and arrays `allclose` to the in-memory spectra; JSON `*_ref` keys resolve to existing sidecar entries (namespaced by target).
- Missing/wrong `schema_version` is detected on read.

### Step 8 — End-to-end CLI runner *(KV milestone)*
**Build:** `python -m tensor_spectra run --config ... [overrides]`; `--dry-run`, `--skip-existing`; wiring + progress + error handling. Default targets: `kv_cache.K, kv_cache.V`.
**Definition of Done / tests:**
- `run --config tests/configs/tiny.yaml` exits 0 and writes a schema-valid log.
- **E2E reproducibility:** two full runs → identical metrics (volatile fields masked).
- A CLI override (e.g. `--analysis.compute_singular_vectors false`) measurably changes the output.
- **Fault tolerance:** an injected malformed sample is recorded under `failures` (with its `target`), the run continues, and the summary reports the failure count.
- `--dry-run` reports the planned **target × task × length × sample** grid, including per-target architecture support, without running analysis.

### Step 9 — Additional built-in targets
**Build:** the remaining plugins — `queries.Q` (hooks), `hidden_states` (`output_hidden_states`), `mlp_activations` (hooks, configurable hook point), `attention_probs` (eager hooks, `max_sequence_length` guard, randomized SVD path), `weights.*` (`state_dict`, optional per-head split; static, model-level serialization). One shared forward pass captures all selected activation targets (NFR-P4).
**Definition of Done / tests:**
- **Shapes & semantics:** each target yields the shapes and `axes` of the §4.1 table on the tiny model (MHA and GQA variants).
- **hidden_states:** matches `model(..., output_hidden_states=True)` outputs exactly (`allclose`, atol 0, CPU fp32); `include_embeddings` toggles the layer-0 record.
- **queries/mlp hooks:** hook-captured tensors equal a reference re-computation from the tiny model's own projections (`allclose`); the hook point is recorded in `flags`.
- **attention_probs:** capture forces + records `attn_implementation=eager`; each row sums to 1; the causal mask zeroes the strict upper triangle; requesting $S >$ `max_sequence_length` fails at dry-run; randomized top-$k$ singular values match full SVD on a small case within tolerance and carry the `truncated@k` flag.
- **weights:** extracted matrices are bit-identical to `state_dict` entries (after fp32 upcast); per-head split concatenates back to the original; a **weights-only** run performs no forward pass and no data loading, and serializes under `model_level`.
- **Shared pass:** selecting `kv_cache.* + hidden_states + queries.Q` runs **one** forward per sample (assert via a forward-call counter).
- **E2E:** the Step-8 CLI run with `targets.selected: [kv_cache.K, hidden_states, weights.q_proj]` produces a schema-valid, reproducible log.

### Step 10 — Inter-layer similarity & clustering
**Build:** `analysis/crosslayer.py` — per target: the layer×layer similarity matrix (linear CKA by default for activation targets; principal-angle/Grassmann and spectral-profile divergence for all; Procrustes/raw optional), the adjacent-layer trajectory, and clustering (agglomerative + silhouette → labels + linkage). Granularity `layer` (unit-concatenated) or `per_unit` (optional Hungarian matching). Cross-target cluster-agreement (adjusted Rand index) as post-processing.
**Definition of Done / tests:**
- **CKA invariances:** $\mathrm{CKA}(X,X)=1$; $\mathrm{CKA}(X,XR)=1$ for orthonormal $R$; $\mathrm{CKA}(X,cX)=1$ for $c>0$; CKA of two independent Gaussian matrices is below a small threshold.
- **Principal-angle limits:** identical subspaces → all $\theta_l=0$ (similarity 1, chordal distance 0); orthogonal subspaces → $\theta_l=\pi/2$.
- **Matrix structure:** $M$ is symmetric with unit diagonal; `adjacent_curve` has length $L-1$ and equals the first super-diagonal of $M$.
- **Clustering recovery:** on a synthetic 2-block construction (two groups of near-duplicate layer matrices) the clusterer recovers the two blocks and silhouette exceeds a threshold; all-identical input collapses to a single cluster.
- **Target-class dispatch:** requesting token-anchored CKA on a static (weights) target is rejected with a clear message; subspace/spectral measures run on both classes.
- **Cross-target agreement:** identical label vectors → ARI = 1; independent random labels → ARI ≈ 0.
- **Reproducibility:** same seed → identical $M$ and labels.

### Step 11 — Approximation error: low-rank & quantization (reconstruction)
**Build:** `approx/low_rank.py`, `approx/quant.py`, `approx/combined.py`, including the activation-aware **whitened** low-rank variant. Target-agnostic (operates on `MatrixRecord`s); emits the curves into the JSON `approximation` block per target.
**Definition of Done / tests (analytic cross-checks):**
- **Low-rank exactness:** $\epsilon_F(k)$ equals $\sqrt{1-E(k)}$ from the singular values to `1e-10`; $\epsilon_2(k)=\sigma_{k+1}/\sigma_1$; both monotonically non-increasing in $k$; $\epsilon_F(\mathrm{rank}(A))=0$.
- **Eckart–Young optimality:** truncated-SVD Frobenius error $\le$ that of a random rank-$k$ projection of the same matrix.
- **Quantization analytic:** for entries uniform on $[a,b]$, per-tensor uniform-quant MSE $\approx s^2/12$ (within tolerance); error monotonically non-increasing in $b$; SQNR rises $\approx 6$ dB per added bit on well-behaved data.
- **Granularity effect:** with planted per-column outliers, per-column error < per-tensor; with planted per-row outliers, per-row error < per-tensor (reproduces the K-vs-V rationale, stated axis-generically).
- **Whitening:** on a correlated synthetic matrix, the whitened variant reduces $k_{0.95}$ vs raw.
- **Combined Pareto:** the budget→bytes accounting matches $(R+C)\,k\,b$ (+ scales) within tolerance, and increasing the budget never increases the best achievable error.
- **Target-agnostic check:** the same curves run unchanged on a synthetic weights-semantics record.

### Step 12 — Approximation error: attention-aware (functional) + pre/post-RoPE
**Build:** `approx/functional.py` — using the `queries.Q` target, compute logit error and attention-output error (causal mask, $\tau=1/\sqrt d$) under low-rank/quant approximations of K and V; plus a pre- vs post-RoPE comparison mode. Config-gated to KV targets; requesting it without `queries.Q` selected fails at validation.
**Definition of Done / tests:**
- **Sanity:** with no approximation, logit and attention-output error are exactly 0.
- **Monotonicity:** both errors are non-increasing as $k$ (or $b$) increases, and ≈ 0 at full rank / full precision.
- **Gating:** `attention_aware.enabled: true` without `queries.Q` in `targets.selected` is a config error.
- **Pre/post-RoPE:** the comparison runs end to end and reports both spectra; a sanity test asserts they differ on a RoPE model.

> Steps 10–12 are gated by `cross_layer.enabled` / `approximation.enabled`; they need singular **vectors** (and, for functional error, `queries.Q`), so they are heavier than the scalar engine and off the critical path for a minimal run.

### Step 13 — Static figure module (matplotlib → PNG/PGF)
**Build:** `viz/` — a config/CLI-driven figure catalogue that consumes one or more `result.json` files (resolving `.npz` sidecars for full spectra) and renders via matplotlib. A pure `viz/data.py` layer turns JSON(+sidecar) into tidy series **keyed by target**; `viz/figures.py` draws; `viz/style.py` sets a shared, reproducible style (rcParams, colorblind-safe palette, fixed sizes/DPI). Output is **PNG** (standalone raster) or **PGF** (LaTeX-native vector, `\input{}`-able and font-matched to the paper), selectable by parameter. CLI: `python -m tensor_spectra figures --input <json|dir> --format pgf --out figs/ [--only ...] [--targets ...]`.

The catalogue (each filterable by target/model/length/layer/unit; axis labels derived from the recorded `axes` semantics):
- **Spectra:** σ vs index (log-y) with the fitted decay overlay; cumulative energy $E(k)$ curves.
- **Rank by depth:** effective/stable/energy rank vs layer, overlaying selected targets (e.g. K vs V vs hidden states); condition number vs layer.
- **Rank vs sequence length:** the hero plot (aggregates multiple runs), log–log, per target (activation targets only).
- **Layer×unit heatmaps** of any per-unit metric (effective rank, energy-rank), per target.
- **Norms:** per-row / per-column norm distributions; per-column outlier (massive-activation) bars — labeled per the target's semantics.
- **Inter-layer (§10.6):** the $L\times L$ similarity heatmap, the adjacent-layer trajectory, and the clustering **dendrogram** (from the linkage), per target; cross-target cluster-agreement summary.
- **Approximation (§10.7):** low-rank error vs rank; quantization error / SQNR vs bits across granularities; combined error-vs-memory Pareto; attention-aware error vs rank/bits (when present).

**Definition of Done / tests (headless, Agg backend):**
- Given a small synthetic `result.json` (+ sidecar) containing two targets, the requested figures are produced per target; each output file exists, is non-empty, and has the right extension.
- **Format validity:** PNG files start with the PNG magic bytes and reload to an array; PGF files are text containing the expected `pgfpicture` / `\input`-able markup.
- **Determinism:** re-running yields byte-identical PGF and identical PNG pixel data (compare reloaded arrays); figure metadata timestamps are fixed/stripped for byte-stability where feasible.
- **Selection & format:** `--only inter_layer` and `--targets kv_cache.K` emit only those subsets; `--format png|pgf` switches backend/extension.
- **Axis labeling:** a weights-target figure labels rows/cols per its semantics (no "token" leakage) — asserted on the rendered axis text.
- **Missing-data handling:** a summary-only JSON (no spectra) skips spectra-level figures with a logged warning and still emits the summary/aggregate figures; a missing sidecar referenced by `*_ref` is reported, not fatal.
- **Schema check:** an incompatible `schema_version` is refused with a clear message.

### Step 14 — Interactive web explorer
**Build:** `web/` — a local viewer to load a `result.json` and explore it dynamically. *Primary:* a Plotly **Dash** app launched by `python -m tensor_spectra explore [--port ...]` that (a) loads a JSON via an upload widget or a path field, (b) reuses the same pure `viz/data.py` layer (and can read the `.npz` sidecar server-side, so spectra views work without embedding), (c) exposes widgets — **target selector**, metric, layer/unit selectors, sequence-length selector/overlay, per-series visibility toggles — that update plots reactively, and (d) **saves the current plot** via Plotly's native PNG/SVG export plus a format-choice download button. A fully client-side single-file **HTML + Plotly.js** build (no server; loads JSON via the browser File API; summary+aggregate level, and spectra when embedded) is offered as a zero-install, shareable alternative. *No browser-storage dependency:* view state lives in memory; an optional "view preset" can be exported/imported as a small JSON.

Controls / views: pick run/model (overlay multiple runs or lengths), **target** (overlay several, e.g. K vs V vs hidden states), metric, layer & unit (sliders / multiselect), sequence length; toggle individual series; choose line-vs-heatmap where applicable; set thresholds. Views mirror the static catalogue (rank-by-depth, rank-vs-length, layer×unit heatmap, inter-layer similarity heatmap + dendrogram, approximation curves and Pareto). "Download plot" exports PNG / SVG / PDF of the current view.

**Definition of Done / tests:**
- **Pure layer (unit, no browser):** the `viz/data.py` selectors shared by figures and the web app are unit-tested — given a sample JSON with multiple targets they return the expected series for each view and target (this is where most correctness lives, mirroring NFR-Q3).
- **App smoke (e2e, opt-in `@pytest.mark.slow`, headless browser via Playwright):** the app starts, a sample JSON loads, controls populate with the correct counts of targets/layers/units/metrics, changing the target or a control re-renders the plot, and the download button yields a non-empty image file.
- **Robustness:** malformed/incompatible JSON shows an inline error (not a blank page); a JSON without spectra disables spectra views gracefully; a JSON with a single target hides the target selector's overlay affordances.

---

## 13. Cross-Cutting Testing Strategy

- **Unit** (Steps 0,1,5,7,11): pure functions, exact numeric assertions, no model required.
- **Integration** (Steps 2,3,4,6,9): tiny models on CPU; shape/determinism/semantics checks per target.
- **System** (Steps 8,9-E2E): full E2E on tiny configs (KV-only, then multi-target); reproducibility diff.
- **Slow / opt-in** (`@pytest.mark.slow`): real benchmarks, real (small) models, long lengths, browser e2e.
- **Reproducibility regression:** stored "golden" JSONs (volatile fields masked) for the tiny E2E configs — one KV-only, one multi-target — diffed in CI.
- **Property-based (optional):** for the spectral engine, `hypothesis`-generated matrices asserting invariants (e.g. `stable_rank ≤ numerical_rank ≤ min(R,C)`, `nuclear ≥ frobenius ≥ spectral`).
- **Analytic cross-checks (Steps 10–12):** CKA invariances, principal-angle limits, the Eckart–Young identity $\epsilon_F(k)=\sqrt{1-E(k)}$, and uniform-quant MSE $\approx s^2/12$ are asserted against closed-form values, independent of any model or target.
- **Target-leakage guard:** synthetic bundles with non-token semantics are pushed through orchestration, approximation, and figures to assert no stage silently assumes the KV cache.
- **Visualization (Steps 13–14):** figure tests run **headless** (Agg backend) and assert file validity + content-determinism; the web app's correctness lives in the unit-tested pure data layer (`viz/data.py`), with an opt-in Playwright e2e smoke test for the live UI and the download button.

---

## 14. Risks & Open Questions

- **R1 — "Rank measured" vs "rank that matters."** The spectral rank of a captured matrix may not equal the rank relevant to the model's computation or to downstream accuracy (the ASVD/SVD-LLM critique). *Mitigation:* whitening mode (Step 11), attention-aware functional error (Step 12), and the downstream-validation experiment in the roadmap.
- **R2 — Post-RoPE confound.** Default post-RoPE capture of K (and Q) may over- or under-state compressibility relative to pre-RoPE. *Mitigation:* optional pre-RoPE hook capture + explicit comparison; report both.
- **R3 — JSON size blow-up.** Full spectra over many targets/layers/units/samples are large. *Mitigation:* verbosity tiers + `.npz` sidecar (NFR-P1) + per-target selection.
- **R4 — Architecture coupling of hooks.** Hook-based targets (`queries`, `mlp_activations`, `attention_probs`, pre-RoPE) are model-family-specific. *Mitigation:* the registry's per-target **architecture-support declaration** (NFR-Q4) rejected at dry-run; `kv_cache` (via `past_key_values`), `hidden_states` (via `output_hidden_states`), and `weights` (via `state_dict`) remain the universal, portable core.
- **R5 — Determinism limits.** Cross-hardware bitwise determinism is impossible to promise. *Mitigation:* environment block + the explicit contract in NFR-R7.
- **R6 — Memory/time at long context.** $S=128\mathrm{k}$ prefill is expensive even read-only, and `attention_probs` is $O(S^2)$ per (layer, head). *Mitigation:* thin SVD (NFR-P3), the `attention_probs` length guard + randomized SVD, length sweeps that stop where hardware permits, and per-sample fault tolerance.
- **R7 — Inter-layer similarity is metric-dependent.** CKA, principal angles, and spectral-profile divergence can rank layer pairs differently, and CKA has known sensitivities; entry-wise (raw Frobenius) comparison is unreliable across layers' differing bases, and token-anchored CKA is undefined for static targets. *Mitigation:* report multiple measures, lead with linear CKA anchored to the shared token axis for activation targets and subspace measures for static targets, treat clusters as descriptive (dendrogram + silhouette) rather than definitive, and label raw Frobenius as reference-only.
- **R8 — Approximation error: raw vs functional.** Raw-matrix reconstruction error (Eckart–Young / quantization MSE) is a *proxy*; what governs accuracy is the model's output and, ultimately, task performance. *Mitigation:* provide the attention-aware functional-error mode for KV targets (Step 12), scope functional claims to targets where a functional mode exists, and connect to the downstream bridge experiment in the roadmap rather than claiming raw error implies accuracy.
- **R9 — Figure data & toolchain dependencies.** Spectra-level figures need verbosity ≥ `spectra` or the `.npz` sidecar; PGF output needs a working LaTeX install. *Mitigation:* skip-with-warning for missing arrays, keep PNG as the dependency-free default, and document the LaTeX requirement for PGF.
- **R10 — Web explorer at scale.** A large `result.json` (many targets/layers/units/samples) can strain browser memory on a single client-side load. *Mitigation:* the pure `viz/data.py` layer pre-aggregates; the Dash variant reads the sidecar server-side; default views operate at summary/aggregate level with spectra views opt-in; recommend filtering targets before loading very large runs.
- **R11 — Target sprawl.** Each added target multiplies the test/metric/figure surface and invites scope creep toward a generic interpretability tool (NG3). *Mitigation:* the registry keeps target semantics fixed and declared; new targets must ship the §4.1 table row, the semantics, and the Step-9-style test set; the analysis/figure catalogue stays fixed and target-agnostic.

---

## 15. Future Extensions

- Batch/sample-level parallel analysis across processes or GPUs.
- Additional benchmark adapters (LongBench, ∞Bench, PG19 perplexity windows, code).
- Decode-time (generation-phase) cache growth analysis, not just prefill.
- Additional targets: layer-norm statistics, attention *outputs* (post-`o_proj`), embedding matrices, LoRA/adapter deltas.
- A **layer-output functional error** for weight targets (the analogue of the attention-aware mode).
- A lightweight aggregation/reporting module turning many `result.json` into tables and plots.
- Coupling spectral metrics to a learned/heuristic **rank-allocation rule** consumable by a real compressor.
- **Cross-model** and **cross-target** similarity beyond cluster agreement (does layer $\ell$'s K resemble its V, or the same layer in another model?).
- Turning the discovered layer groups (§10.6) into **shared cross-layer low-rank bases** (xKV-style) and measuring the resulting accuracy/memory trade-off against the per-layer baseline.
- A **multi-run comparison gallery** (small multiples across models/lengths/targets) and a one-command **static-HTML export** of a run for sharing without a server.
- Hosting the explorer as a lightweight read-only **shared dashboard** for collaborators.

---

## Appendix A — Example CLI

```bash
# validate + plan only (reports the target × task × length × sample grid)
python -m tensor_spectra run --config configs/llama32_ruler.yaml --dry-run

# full run with overrides (KV default)
python -m tensor_spectra run --config configs/llama32_ruler.yaml \
    --data.sequence_lengths "[1024,4096,16384,32768]" \
    --data.n_samples 100 \
    --output.verbosity spectra

# analyze the residual stream and the cache together
python -m tensor_spectra run --config configs/llama32_ruler.yaml \
    --targets.selected "[kv_cache.K,kv_cache.V,hidden_states]"

# static, model-only analysis of the weight matrices (no benchmark, no forward pass)
python -m tensor_spectra run --config configs/llama32_weights.yaml \
    --targets.selected "[weights.q_proj,weights.k_proj,weights.v_proj,weights.o_proj]"

# idempotent re-run (skips completed grid cells)
python -m tensor_spectra run --config configs/llama32_ruler.yaml --skip-existing

# render the static figure catalogue as LaTeX-ready PGF (filtered)
python -m tensor_spectra figures --input runs/ --format pgf --out figs/ \
    --only inter_layer,approximation --targets kv_cache.K,hidden_states

# render only PNGs for a single run
python -m tensor_spectra figures --input runs/llama32-1b_ruler_niah/result.json --format png

# launch the interactive web explorer (load a JSON, save plots from the UI)
python -m tensor_spectra explore --port 8050
```

## Appendix B — Suggested repository layout

```
tensor_spectra/
  __init__.py
  config/        schema.py  loader.py  hashing.py
  repro/         seeding.py  environment.py
  models/        loader.py  introspect.py
  data/          base.py  synthetic.py  ruler.py  longbench.py
  extraction/    driver.py  container.py  registry.py
    targets/     kv_cache.py  queries.py  hidden_states.py  mlp.py
                 attention_probs.py  weights.py
  spectral/      metrics.py  decay.py  subspace.py
  analysis/      orchestrate.py  aggregate.py  crosslayer.py
  approx/        low_rank.py  quant.py  combined.py  functional.py
  viz/           data.py  figures.py  style.py
  web/           app.py  index.html  app.js  style.css
  logging/       serialize.py  schema.json  sidecar.py
  cli/           __main__.py
tests/
  unit/  integration/  system/  configs/  golden/
pyproject.toml  README.md
```
