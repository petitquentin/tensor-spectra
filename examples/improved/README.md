# Improved analysis presets

Run `run.sh <preset>` from the repository root. Presets are defined in
[`presets.sh`](presets.sh) (model, run name, result and figure directories); the shared
`_run.sh` runner saves sequence-length-scoped results and renders figures from all saved
sweeps in that experiment family. `bash examples/improved/run.sh --list` prints the presets.

| Preset | Default model |
| --- | --- |
| `tinyllama` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` |
| `smollm2_135m` | `HuggingFaceTB/SmolLM2-135M` |
| `llama32_1b` | `meta-llama/Llama-3.2-1B` |
| `llama31_8b` | `meta-llama/Llama-3.1-8B` |
| `llama31_8b_instruct` | `meta-llama/Llama-3.1-8B-Instruct` |
| `qwen25_3b` | `Qwen/Qwen2.5-3B-Instruct` |
| `qwen25_7b` | `Qwen/Qwen2.5-7B-Instruct` |
| `qwen25_14b` | `Qwen/Qwen2.5-14B-Instruct` |

```bash
SEQUENCE_LENGTHS=128,256 N_SAMPLES=3 \
  bash examples/improved/run.sh tinyllama
```

To add a model, append one line to `presets.sh`.

Defaults include largest/smallest singular values versus Layer ID
(`singular_values_depth`) and the largest-to-smallest ratio
(`singular_value_ratio_depth`), alongside the other spectral figures. Spectra
are saved at per-unit granularity. Every available sequence length gets its own
endpoint and ratio figures.

The Qwen 14B preset uses `runs/improved/qwen25-14B/` and `figures/improved/qwen25-14B/`;
the other presets use their model-specific directory names under `runs/improved/`
and `figures/improved/`.

Environment overrides:

- `MODEL`, `REVISION`, `DEVICE_MAP`, `DTYPE`, `ATTN_IMPLEMENTATION`: model loading.
- `SEQUENCE_LENGTHS`, `N_SAMPLES`, `TARGETS`, `EXPAND_GQA=1`: analysis selection.
- `RUN_NAME`, `OUTPUT_DIR`, `FIGURE_DIR`: experiment names and output locations.
- `FIGURES`, `DPI`: figure selection and resolution.
- `SKIP_EXISTING=1`: reuse an existing analysis and rebuild the figures.
- `APPROXIMATION=1`: add approximation analysis and its figure.
- `NO_FIGURES=1`: analyze without rendering.
- `DRY_RUN=1`: write configuration and print the plan without analysis or figures.

Keep the same revision and analysis settings when aggregating saved sweeps.
Use separate experiment directories when changing those settings.

[`full/run.sh`](full/README.md) takes the same presets, analysis, and figures,
but default to all powers of two from 32 through the model's configured context
limit instead of stopping at 2048.
