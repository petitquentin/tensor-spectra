# Benchmarks

`bench_analysis.py` times each analysis stage (`spectral`, `crosslayer`, `approximation`,
`functional`, `run`) on deterministic synthetic bundles shaped like real models
(`tensor_spectra.testing.PRESETS`). No model is loaded.

```bash
# Measure and save a report
uv run python benchmarks/bench_analysis.py --preset tinyllama --seq-len 512 --save after.json

# Compare with the committed baseline (same preset/shape/targets)
uv run python benchmarks/bench_analysis.py --preset tinyllama --seq-len 512 \
    --stages spectral crosslayer approximation functional \
    --compare benchmarks/baselines/tinyllama-s512.json

# Find hot spots of one stage
uv run python benchmarks/bench_analysis.py --preset tinyllama --stages crosslayer --profile
```

Config overrides use the run configuration syntax, one token per `--override`:
`--override=--approximation.enabled --override=false`.

`baselines/` holds reference reports recorded before the performance refactor; each embeds its
environment (CPU count, torch version, threads), so compare on the same machine.
