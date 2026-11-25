# Full context sweeps

Run any preset of [`../presets.sh`](../presets.sh) from the repository root:

```bash
bash examples/improved/full/run.sh tinyllama
```

This script reuses the parent directory's presets and analysis/figure runner. By
default, they read `max_position_embeddings` with Hugging Face `AutoConfig`
for the selected `MODEL` and `REVISION`, without loading model weights, then
test every power of two starting at 32 and not exceeding that limit. For
example, a limit of 2048 gives `32,64,128,256,512,1024,2048`. A limit that is
not a power of two stops at the largest power of two below it. Missing or
invalid limits cause an error rather than silently choosing a fallback.

This uses the context window declared by the model configuration; it does not
enable additional context extensions such as custom RoPE scaling. Available
GPU memory can limit which lengths can actually be analyzed.

All [parent preset overrides](../README.md) still apply. In particular,
`SEQUENCE_LENGTHS` explicitly overrides automatic discovery, and `MODEL`
changes the model whose context limit is read. A dry run also reads the model
configuration, so it requires cached configuration or Hugging Face access
(and authentication for gated models).

```bash
DRY_RUN=1 bash examples/improved/full/run.sh llama32_1b
SEQUENCE_LENGTHS=32,64,128 bash examples/improved/full/run.sh tinyllama
```

Default run names and output directories match the parent presets; results
retain the usual sequence-length suffixes, and figures combine saved sweeps
from that experiment family. Use `OUTPUT_DIR`, `FIGURE_DIR`, and `RUN_NAME`
to keep experiments separate when changing analysis settings.
