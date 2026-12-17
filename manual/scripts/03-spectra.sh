#!/usr/bin/env bash
# Chapter 3: run the analysis (GPU, ~30 s on an RTX 5000 Ada) and render its figures.
# Run from the repository root: bash manual/scripts/03-spectra.sh
# Set SKIP_RUN=1 to only render figures from an existing result.
# Arguments go to the run, e.g. --model.device_map mps or cpu (the configurations set cuda).
set -euo pipefail

RESULT=runs/manual/ch03-spectra/result.json
OUT=manual/figures/03-spectra

if [[ -z "${SKIP_RUN:-}" ]]; then
  uv run python -m tensor_spectra run --config manual/configs/03-spectra.yaml "$@"
fi

rm -rf "$OUT"
uv run python -m tensor_spectra figures --input "$RESULT" --format pgf --out "$OUT" \
  --sequence-lengths 8192 --only spectra,rank_depth,heatmap,layer_spectra \
  --targets kv_cache.K kv_cache.V queries.Q
