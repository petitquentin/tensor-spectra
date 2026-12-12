# Examples

Scripts under [`examples/`](../examples/) run real models end to end. Run them from the repository root.

## KV extraction reports (Llama 3.1 8B and smaller presets)

[`examples/llama31_8b_kv.py`](../examples/llama31_8b_kv.py) loads the gated Llama 3.1 8B model,
runs a short prompt, and prints architecture metadata plus compact K/V extraction summaries. After
accepting the model license, authenticate once and run it:

```bash
hf auth login
uv run python examples/llama31_8b_kv.py
```

The example automatically resolves the current `main` revision to its immutable commit SHA and
prints that value. This keeps the run reproducible without making the first invocation awkward.
To repeat the exact checkpoint later, pass the printed value with `--revision <commit-sha>`.

The default bf16 checkpoint needs roughly 16 GB just for model weights; additional memory is
required for inference and the cache. `--device-map auto` allows Accelerate to shard or offload
when needed, though sufficient GPU memory is strongly recommended.

Smaller presets use the same report code and are friendlier for local experiments:

```bash
# Gated Meta model, approximately 2 GB in bf16
uv run python examples/llama32_1b_kv.py

# Open 1.1B model, approximately 2.2 GB in bf16
uv run python examples/tinyllama_1b_kv.py

# Open 135M model, approximately 270 MB in bf16
uv run python examples/smollm2_135m_kv.py
```

Every preset accepts the same options, including `--prompt`, `--max-length`, `--dtype`,
`--device-map`, `--revision`, and `--expand-gqa`.

Maximum-information Qwen2.5 Instruct examples are available as shell wrappers around the
end-to-end spectra runner:

```bash
bash examples/run_qwen25_3b_instruct_max_analysis.sh
bash examples/run_qwen25_7b_instruct_max_analysis.sh
```

They select KV cache, queries, hidden states, MLP activations, attention probabilities, static
weights, singular vectors, row/column value-statistic vectors, cross-layer analysis, and
approximation curves. These presets are intentionally heavy; use environment variables such as
`SEQUENCE_LENGTHS`, `N_SAMPLES`, `OUTPUT_VERBOSITY`, `TARGETS`, `NO_FIGURES=1`, or `DRY_RUN=1` to
scale them to available hardware.

Improved presets for every example model are in `examples/improved/`:

```bash
bash examples/improved/run.sh --list      # tinyllama, smollm2_135m, llama32_1b, ...
bash examples/improved/run.sh tinyllama
bash examples/improved/full/run.sh qwen25_14b   # sweep up to the model context limit
```

All presets include `singular_values_depth` (largest/smallest values) and
`condition_number_depth` (their ratio, the condition number) by default. They analyze Q/K/V and
hidden states over lengths 32–2048 and share `examples/improved/_run.sh`.
Each model has separate result and figure directories. The Qwen 14B preset saves length-scoped
results in `runs/improved/qwen25-14B/`, and renders combined PNG figures directly into
`figures/improved/qwen25-14B/`. Set `APPROXIMATION=1` to add compression figures or
`SKIP_EXISTING=1` to reuse saved analysis. Model weights alone take approximately 28 GB in bf16.
Keep the same model revision and analysis settings when combining saved sweeps; use a separate
`OUTPUT_DIR` and `FIGURE_DIR` for a different experiment.

Spectra-runner outputs are scoped by their sequence-length list, so separate invocations do not
overwrite one another. For example, `SEQUENCE_LENGTHS=128` writes under a `-s128` run and figure
directory, while longer sweeps use a compact range/count/hash suffix. The other shell wrappers enable
`AGGREGATE_EXISTING=1` by default: after each run, they also rebuild a `-combined` figure directory
from all preserved length runs sharing the same base `RUN_NAME`. Set `FLAT_OUTPUT=1` only when the
old overwrite-prone layout is intentionally wanted. `SKIP_EXISTING=1` now skips model analysis but
still regenerates the latest figures from the saved result.
