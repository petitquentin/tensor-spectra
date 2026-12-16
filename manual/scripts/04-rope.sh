#!/usr/bin/env bash
# Chapter 4: run the pre/post-RoPE analysis (GPU, ~35 s on an RTX 5000 Ada) and render its
# figures (PGF) and pgfplots tables. Run from the repository root:
#   bash manual/scripts/04-rope.sh        (SKIP_RUN=1 to only render)
# Arguments go to the run, e.g. --model.device_map mps or cpu (the configurations set cuda).
set -euo pipefail

RESULT=runs/manual/ch04-rope/result.json
OUT=manual/figures/04-rope

if [[ -z "${SKIP_RUN:-}" ]]; then
  uv run python -m tensor_spectra run --config manual/configs/04-rope.yaml "$@"
fi

rm -rf "$OUT"
uv run python -m tensor_spectra figures --input "$RESULT" --format pgf --out "$OUT" \
  --sequence-lengths 8192 --only rope_comparison
uv run python -m tensor_spectra figures --input "$RESULT" --format dat --out "$OUT" \
  --sequence-lengths 8192 --only rope_comparison
