# Improved analysis presets

Run these scripts from the repository root. Each preset uses the shared
`_run.sh` runner, saves sequence-length-scoped results, and renders figures from
all saved sweeps in that experiment family.

| Script | Default model |
| --- | --- |
| `run_tinyllama_improved.sh` | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` |
| `run_smollm2_135m_improved.sh` | `HuggingFaceTB/SmolLM2-135M` |
| `run_llama32_1b_improved.sh` | `meta-llama/Llama-3.2-1B` |
| `run_llama31_8b_improved.sh` | `meta-llama/Llama-3.1-8B` |
| `run_llama31_8b_instruct_improved.sh` | `meta-llama/Llama-3.1-8B-Instruct` |
| `run_qwen25_3b_improved.sh` | `Qwen/Qwen2.5-3B-Instruct` |
| `run_qwen25_7b_improved.sh` | `Qwen/Qwen2.5-7B-Instruct` |
| `run_qwen25_14b_improved.sh` | `Qwen/Qwen2.5-14B-Instruct` |

```bash
SEQUENCE_LENGTHS=128,256 N_SAMPLES=3 \
  bash examples/improved/run_tinyllama_improved.sh
```

Defaults include largest/smallest singular values versus Layer ID
(`singular_values_depth`) and the largest-to-smallest ratio
(`singular_value_ratio_depth`), alongside the other spectral figures. Spectra
are saved at per-unit granularity. Every available sequence length gets its own
endpoint and ratio figures.

The Qwen 14B preset was moved here from `examples/run_qwen25_14b_improved.sh`.
It retains `runs/improved/qwen25-14B/` and `figures/improved/qwen25-14B/`.
The other presets use their model-specific directory names under `runs/improved/`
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

The presets in [`full/`](full/README.md) use the same analysis and figures,
but default to all powers of two from 32 through the model's configured context
limit instead of stopping at 2048.
